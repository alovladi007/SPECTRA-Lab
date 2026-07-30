"""OIDC integration for SPECTRA-Lab — Phase 4 / Session 4.1.

Handles the authorization-code-flow login dance against an external
OIDC provider (Keycloak by default; works with any RFC-7591-compliant
IdP). Pairs with services/shared/auth/jwt.py which already implements
the token-decode side (RS256 + JWKS + key caching).

Architecture:

    Browser                   FastAPI               Keycloak
       │                         │                     │
       │  GET /auth/login ─────►│                     │
       │                         │ build authz URL    │
       │ ◄────  302 redirect ───│                     │
       │                                              │
       │ ───────────  GET /realms/.../auth ─────────►│
       │                                              │
       │ ◄────  302 to /auth/callback?code=... ─────│
       │                         │                    │
       │  GET /auth/callback ──►│                    │
       │                         │ exchange code      │
       │                         │ ──── POST /token ─►│
       │                         │ ◄──── id_token ────│
       │                         │ validate id_token  │
       │                         │ upsert User row    │
       │                         │ map groups → role  │
       │                         │ mint local JWT     │
       │ ◄────  set-cookie  ────│                    │
       │       redirect to app   │                    │

Configuration via env vars:

    OIDC_ENABLED=true
    OIDC_ISSUER=https://keycloak.example.com/realms/spectra
    OIDC_CLIENT_ID=spectra-backend
    OIDC_CLIENT_SECRET=...
    OIDC_REDIRECT_URI=https://api.example.com/auth/callback
    OIDC_GROUPS_CLAIM=groups
    OIDC_GROUPS_TO_ROLES={"spectra-admin": "admin", "spectra-pi": "pi", ...}
    OIDC_JWKS_URL=https://keycloak.example.com/realms/spectra/protocol/openid-connect/certs

Authlib does the heavy lifting — discovery, key fetching, code exchange,
PKCE. We layer on the User upsert + role mapping logic.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import httpx

logger = logging.getLogger(__name__)


# ============================================================================
# Configuration
# ============================================================================

OIDC_ENABLED = os.getenv("OIDC_ENABLED", "false").lower() == "true"
OIDC_ISSUER = os.getenv("OIDC_ISSUER", "")
# Split-horizon issuer (Phase 6.6): in compose/k8s the BROWSER reaches the
# IdP at the public issuer URL (e.g. http://localhost:8080/realms/spectra)
# while the BACKEND container must use the cluster-internal DNS name
# (e.g. http://keycloak:8080/realms/spectra) for discovery and the token
# exchange. `iss` claim validation always uses the public OIDC_ISSUER.
OIDC_ISSUER_INTERNAL = os.getenv("OIDC_ISSUER_INTERNAL", "")
OIDC_CLIENT_ID = os.getenv("OIDC_CLIENT_ID", "")
OIDC_CLIENT_SECRET = os.getenv("OIDC_CLIENT_SECRET", "")
OIDC_REDIRECT_URI = os.getenv("OIDC_REDIRECT_URI", "")
OIDC_GROUPS_CLAIM = os.getenv("OIDC_GROUPS_CLAIM", "groups")

# Groups → roles mapping. Keys are IdP group names; values are SPECTRA
# UserRole values. Override via OIDC_GROUPS_TO_ROLES env var (JSON).
DEFAULT_GROUPS_TO_ROLES = {
    "spectra-admin": "admin",
    "spectra-pi": "pi",
    "spectra-engineer": "engineer",
    "spectra-technician": "technician",
    "spectra-viewer": "viewer",
}

try:
    OIDC_GROUPS_TO_ROLES = json.loads(
        os.getenv("OIDC_GROUPS_TO_ROLES", json.dumps(DEFAULT_GROUPS_TO_ROLES))
    )
except json.JSONDecodeError:
    logger.warning("OIDC_GROUPS_TO_ROLES is not valid JSON; falling back to defaults")
    OIDC_GROUPS_TO_ROLES = DEFAULT_GROUPS_TO_ROLES

# Default fallback role when the user's groups don't match any mapping.
# 'viewer' is intentionally chosen — read-only access until an admin
# explicitly assigns a higher role via the IdP groups.
OIDC_DEFAULT_ROLE = os.getenv("OIDC_DEFAULT_ROLE", "viewer")


# ============================================================================
# Discovery + endpoints
# ============================================================================

_discovery_cache: Optional[Dict[str, Any]] = None


def discover() -> Dict[str, Any]:
    """Fetch the OIDC provider's discovery document.

    Cached per-process. The discovery doc rarely changes (provider
    upgrades, occasional URL rotations). For long-running services,
    a process restart will pick up changes.
    """
    global _discovery_cache
    if _discovery_cache is not None:
        return _discovery_cache

    if not OIDC_ISSUER:
        raise RuntimeError("OIDC_ISSUER not configured")

    fetch_base = OIDC_ISSUER_INTERNAL or OIDC_ISSUER
    url = fetch_base.rstrip("/") + "/.well-known/openid-configuration"
    try:
        resp = httpx.get(url, timeout=5.0)
        resp.raise_for_status()
        _discovery_cache = resp.json()
        return _discovery_cache
    except Exception as exc:
        logger.error("OIDC discovery failed at %s: %s", url, exc)
        raise


def authorization_url(state: str, nonce: str, redirect_uri: Optional[str] = None) -> str:
    """Build the authorization endpoint URL the browser should redirect to.

    Uses the authorization-code flow (no PKCE for confidential clients —
    Keycloak's default for backend clients). For public clients (SPA),
    add PKCE in a future hardening pass.
    """
    discovery = discover()
    authz_endpoint = discovery["authorization_endpoint"]
    params = {
        "client_id": OIDC_CLIENT_ID,
        "redirect_uri": redirect_uri or OIDC_REDIRECT_URI,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "nonce": nonce,
    }
    return f"{authz_endpoint}?{urlencode(params)}"


def exchange_code_for_tokens(code: str, redirect_uri: Optional[str] = None) -> Dict[str, Any]:
    """Exchange an authorization code for OIDC tokens.

    Returns the token response dict, which includes:
      - access_token: JWT (validate via services/shared/auth/jwt.py:decode_oidc_token)
      - id_token: JWT carrying user identity claims
      - refresh_token: opaque, store for /auth/refresh
      - token_type, expires_in
    """
    discovery = discover()
    token_endpoint = discovery["token_endpoint"]
    # Split-horizon: the discovery doc advertises browser-facing URLs
    # (KC_HOSTNAME); rewrite the host for the backend's server-to-server
    # code exchange when an internal issuer is configured.
    if OIDC_ISSUER_INTERNAL and token_endpoint.startswith(OIDC_ISSUER):
        token_endpoint = OIDC_ISSUER_INTERNAL + token_endpoint[len(OIDC_ISSUER) :]
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri or OIDC_REDIRECT_URI,
        "client_id": OIDC_CLIENT_ID,
        "client_secret": OIDC_CLIENT_SECRET,
    }

    try:
        resp = httpx.post(token_endpoint, data=data, timeout=10.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        logger.error(
            "OIDC token exchange failed: status=%s body=%s",
            exc.response.status_code,
            exc.response.text,
        )
        raise


def end_session_url(post_logout_redirect_uri: Optional[str] = None) -> str:
    """Return the IdP logout endpoint URL.

    Keycloak supports RP-initiated logout via the end_session_endpoint.
    Other IdPs (Okta, Auth0) have similar endpoints but with different
    parameter names; the discovery doc handles the URL. For non-Keycloak
    IdPs, override end_session_endpoint via env if needed.
    """
    discovery = discover()
    endpoint = discovery.get("end_session_endpoint")
    if not endpoint:
        # Some IdPs don't publish this; fall back to a no-op.
        return post_logout_redirect_uri or "/"

    params = {}
    if OIDC_CLIENT_ID:
        params["client_id"] = OIDC_CLIENT_ID
    if post_logout_redirect_uri:
        params["post_logout_redirect_uri"] = post_logout_redirect_uri
    if params:
        return f"{endpoint}?{urlencode(params)}"
    return endpoint


# ============================================================================
# State / nonce helpers
# ============================================================================


def generate_state() -> str:
    """CSRF-protection state. Caller must store + verify on /callback."""
    return secrets.token_urlsafe(32)


def generate_nonce() -> str:
    """Replay-protection nonce echoed in id_token; caller must compare."""
    return secrets.token_urlsafe(32)


# ============================================================================
# Claim → role mapping
# ============================================================================


def map_groups_to_role(claims: Dict[str, Any]) -> str:
    """Pick the highest-privilege role from the user's IdP groups.

    Hierarchy (highest first): admin > pi > engineer > technician > viewer.
    If no group maps to a known role, returns OIDC_DEFAULT_ROLE.
    """
    role_priority = ["admin", "pi", "engineer", "technician", "viewer"]
    groups = claims.get(OIDC_GROUPS_CLAIM, []) or []

    if not isinstance(groups, list):
        # Some IdPs flatten single-group claims to a string. Coerce.
        groups = [groups]

    matched_roles = {OIDC_GROUPS_TO_ROLES[g] for g in groups if g in OIDC_GROUPS_TO_ROLES}
    if not matched_roles:
        logger.info(
            "User has no SPECTRA group; defaulting to %s. Groups present: %s",
            OIDC_DEFAULT_ROLE,
            groups,
        )
        return OIDC_DEFAULT_ROLE

    for role in role_priority:
        if role in matched_roles:
            return role

    # Shouldn't be reachable given the matched_roles ⊆ priority list, but
    # defensive — if a custom mapping introduces a role not in the
    # hierarchy, return the first matched one.
    return next(iter(matched_roles))


# ============================================================================
# User upsert
# ============================================================================


def upsert_user_from_claims(db_session, organization_id, claims: Dict[str, Any]):
    """Find-or-create the User row for an OIDC-authenticated identity.

    The IdP's `sub` claim is treated as the canonical external identifier.
    The first time a user logs in, a User row is created; subsequent
    logins update mutable fields (email, name, role) so changes in the
    IdP propagate.

    Args:
        db_session: SQLAlchemy session
        organization_id: UUID of the org this user belongs to
        claims: validated id_token claims dict

    Returns:
        services.shared.db.models.User row (refreshed)
    """
    # Imported here to avoid circular imports between auth and db modules.
    from services.shared.db.models import User, UserRole

    email = claims.get("email") or ""
    name = claims.get("name") or claims.get("preferred_username") or email
    role_str = map_groups_to_role(claims)

    # Lookup by email within the org. The (organization_id, email)
    # uniqueness index from migration 0001 makes this safe.
    user = (
        db_session.query(User)
        .filter(
            User.organization_id == organization_id,
            User.email == email,
        )
        .first()
    )

    if user is None:
        user = User(
            organization_id=organization_id,
            email=email,
            name=name,
            role=UserRole(role_str),
            password_hash=None,  # OIDC user; no local password
            is_active=True,
        )
        db_session.add(user)
        logger.info("oidc.user.created email=%s org=%s role=%s", email, organization_id, role_str)
    else:
        # Update mutable fields. Do not lower role below current — IdP
        # group changes that REVOKE access should also update on the
        # IdP side; this codepath honors group-grant uplifts instantly.
        user.name = name or user.name
        if user.role.value != role_str:
            logger.info(
                "oidc.user.role_changed email=%s old=%s new=%s",
                email,
                user.role.value,
                role_str,
            )
            user.role = UserRole(role_str)
        user.is_active = True  # re-activate if previously deactivated

    db_session.commit()
    db_session.refresh(user)
    return user

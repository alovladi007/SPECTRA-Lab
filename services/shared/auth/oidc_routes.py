"""FastAPI routes for the OIDC login flow — Phase 4 / Session 4.1.

Mount with:
    from services.shared.auth.oidc_routes import oidc_router
    app.include_router(oidc_router)

The router exposes three endpoints under /auth:
    GET  /auth/login         Redirect to IdP authorization endpoint
    GET  /auth/callback      Handle code exchange + user upsert
    GET  /auth/logout        Clear session + redirect to IdP logout
    GET  /auth/status        Return whether OIDC is enabled (for clients
                              to know whether to show the "Login with SSO"
                              button vs the local-credentials form)

Sessions are stored in a signed cookie (Starlette SessionMiddleware
should be installed by the host app — see docs/deployment/AUTH.md).
"""

from __future__ import annotations

import logging
import os
from typing import Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from services.shared.auth import oidc
from services.shared.auth.jwt import (
    OIDC_ENABLED,
    create_token_pair,
    decode_oidc_token,
)
from services.shared.db.deps import get_db
from services.shared.middleware.rate_limit import callback_limit, login_limit

logger = logging.getLogger(__name__)


# Frontend URL where /auth/callback should redirect after a successful
# login. Defaults to local Next.js port; override in production via env.
APP_REDIRECT_URL = os.getenv("APP_REDIRECT_URL", "http://localhost:3012")
APP_LOGOUT_REDIRECT_URL = os.getenv("APP_LOGOUT_REDIRECT_URL", APP_REDIRECT_URL)


def _allowed_redirect_origins() -> set:
    """Origins a post-login/logout redirect is permitted to target.

    The configured app URLs' own origins, plus anything explicitly listed in
    OIDC_ALLOWED_REDIRECT_ORIGINS (comma-separated). Deliberately closed by
    default: the callback appends the access AND refresh tokens to the
    redirect URL's fragment, so an unvalidated destination hands an attacker
    a full token pair after an otherwise legitimate SSO login.
    """
    origins = set()
    candidates = [APP_REDIRECT_URL, APP_LOGOUT_REDIRECT_URL]
    candidates += os.getenv("OIDC_ALLOWED_REDIRECT_ORIGINS", "").split(",")
    for raw in candidates:
        raw = (raw or "").strip()
        if not raw:
            continue
        parsed = urlparse(raw)
        if parsed.scheme and parsed.netloc:
            origins.add(f"{parsed.scheme}://{parsed.netloc}")
    return origins


def validate_redirect(candidate: Optional[str], *, default: str) -> str:
    """Return a safe redirect target, or raise 400.

    Relative paths ("/dashboard") are always safe. Absolute URLs must match
    an allowlisted origin. Protocol-relative URLs ("//evil.tld") are rejected
    outright — browsers treat them as absolute, which is exactly the bypass
    a naive startswith("/") check would let through.
    """
    if not candidate:
        return default

    if candidate.startswith("//"):
        logger.warning("oidc.redirect.rejected reason=protocol_relative")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="redirect target is not allowed",
        )

    parsed = urlparse(candidate)
    if not parsed.scheme and not parsed.netloc:
        if not candidate.startswith("/"):
            logger.warning("oidc.redirect.rejected reason=not_absolute_path")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="redirect target is not allowed",
            )
        return candidate

    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in _allowed_redirect_origins():
        logger.warning("oidc.redirect.rejected origin=%s", origin)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="redirect target is not allowed",
        )
    return candidate


# When OIDC issues a user via Keycloak, we need an Organization row to
# associate them with. In the simplest single-tenant setup, the host
# app sets OIDC_DEFAULT_ORG_ID to the canonical org's UUID. Multi-tenant
# IdP integration (mapping IdP-side org claims → SPECTRA orgs) is a
# Phase 4.3 follow-up.
OIDC_DEFAULT_ORG_ID = os.getenv("OIDC_DEFAULT_ORG_ID", "")


oidc_router = APIRouter(prefix="/auth", tags=["auth-oidc"])


@oidc_router.get("/status")
async def oidc_status():
    """Lightweight probe for clients to detect login mode."""
    return {
        "oidc_enabled": OIDC_ENABLED,
        "issuer": oidc.OIDC_ISSUER if OIDC_ENABLED else None,
    }


@oidc_router.get("/login")
@login_limit
async def oidc_login(request: Request, redirect_to: Optional[str] = None):
    """Start the OIDC authorization-code flow.

    Stores `state` and `nonce` in the session for CSRF/replay protection.
    `redirect_to` (optional query param) lets the caller pin a specific
    post-login URL — defaults to APP_REDIRECT_URL.
    """
    if not OIDC_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OIDC is not enabled. Set OIDC_ENABLED=true to use SSO login.",
        )

    state = oidc.generate_state()
    nonce = oidc.generate_nonce()

    # Stash state + nonce + post-login redirect on the session.
    request.session["oidc_state"] = state
    request.session["oidc_nonce"] = nonce
    request.session["oidc_redirect_to"] = validate_redirect(redirect_to, default=APP_REDIRECT_URL)

    url = oidc.authorization_url(state=state, nonce=nonce)
    logger.info(
        "oidc.login.start state=%s redirect_to=%s", state[:8], request.session["oidc_redirect_to"]
    )
    return RedirectResponse(url=url, status_code=status.HTTP_302_FOUND)


@oidc_router.get("/callback")
@callback_limit
async def oidc_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    error_description: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Handle the IdP's redirect back with the authorization code.

    Exchanges the code for tokens, validates the id_token, upserts the
    User, mints a SPECTRA-local JWT pair, and redirects the browser to
    the app with the access token in a fragment (or sets it as a
    secure HttpOnly cookie — current implementation uses fragment for
    SPA-friendliness; cookie variant is a Phase 4 hardening item).
    """
    if not OIDC_ENABLED:
        raise HTTPException(status_code=503, detail="OIDC is not enabled")

    if error:
        logger.warning("oidc.callback.error error=%s desc=%s", error, error_description)
        raise HTTPException(
            status_code=400,
            detail=f"OIDC provider returned error: {error} - {error_description}",
        )

    if not code:
        raise HTTPException(status_code=400, detail="Missing authorization code")

    # CSRF check
    expected_state = request.session.get("oidc_state")
    if not expected_state or state != expected_state:
        logger.warning("oidc.callback.state_mismatch")
        raise HTTPException(status_code=400, detail="State parameter mismatch (possible CSRF)")

    expected_nonce = request.session.get("oidc_nonce")
    redirect_to = validate_redirect(
        request.session.get("oidc_redirect_to"), default=APP_REDIRECT_URL
    )

    # Clear state/nonce from session as soon as they're consumed.
    request.session.pop("oidc_state", None)
    request.session.pop("oidc_nonce", None)
    request.session.pop("oidc_redirect_to", None)

    try:
        tokens = oidc.exchange_code_for_tokens(code)
    except Exception as exc:
        logger.exception("oidc.callback.token_exchange_failed")
        raise HTTPException(status_code=502, detail=f"Token exchange failed: {exc}") from exc

    id_token = tokens.get("id_token")
    if not id_token:
        raise HTTPException(status_code=502, detail="IdP did not return an id_token")

    try:
        claims = decode_oidc_token(id_token, access_token=tokens.get("access_token"))
    except Exception as exc:
        logger.exception("oidc.callback.id_token_validation_failed")
        raise HTTPException(status_code=401, detail=f"id_token validation failed: {exc}") from exc

    # Verify nonce matches what we sent
    if expected_nonce and claims.get("nonce") != expected_nonce:
        logger.warning("oidc.callback.nonce_mismatch")
        raise HTTPException(status_code=400, detail="Nonce mismatch (possible replay)")

    if not OIDC_DEFAULT_ORG_ID:
        raise HTTPException(
            status_code=500,
            detail="OIDC_DEFAULT_ORG_ID not configured; multi-tenant IdP "
            "→ org mapping requires Phase 4.3 work.",
        )

    user = oidc.upsert_user_from_claims(
        db_session=db,
        organization_id=OIDC_DEFAULT_ORG_ID,
        claims=claims,
    )

    spectra_tokens = create_token_pair(
        user_id=str(user.id),
        org_id=str(user.organization_id),
        role=user.role.value,
        email=user.email,
    )

    logger.info(
        "oidc.callback.success user_id=%s email=%s role=%s", user.id, user.email, user.role.value
    )

    # Hand the access token back via URL fragment. The frontend reads
    # window.location.hash on /auth/callback and stashes the token.
    # This is the simplest pattern for SPAs; the harder-but-more-secure
    # variant is HttpOnly cookies, which should land in a Phase 4
    # hardening commit when the frontend is ready for cookie-based auth.
    redirect_url = (
        f"{redirect_to}#access_token={spectra_tokens['access_token']}"
        f"&refresh_token={spectra_tokens['refresh_token']}"
    )
    return RedirectResponse(url=redirect_url, status_code=status.HTTP_302_FOUND)


@oidc_router.get("/logout")
async def oidc_logout(request: Request, post_logout_redirect_uri: Optional[str] = None):
    """RP-initiated logout. Clears the session, then bounces through
    the IdP's end_session endpoint to terminate the SSO session too.
    """
    request.session.clear()

    safe_logout_redirect = validate_redirect(
        post_logout_redirect_uri, default=APP_LOGOUT_REDIRECT_URL
    )

    if not OIDC_ENABLED:
        # Dev mode — just redirect to home.
        return RedirectResponse(
            url=safe_logout_redirect,
            status_code=status.HTTP_302_FOUND,
        )

    end_url = oidc.end_session_url(
        post_logout_redirect_uri=safe_logout_redirect,
    )
    return RedirectResponse(url=end_url, status_code=status.HTTP_302_FOUND)

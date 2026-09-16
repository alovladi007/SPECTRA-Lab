"""
services/shared/auth/jwt.py

JWT token handling for SPECTRA-Lab Platform.
Supports both dev mode (HS256 with shared secret) and production mode (RS256 with OIDC/JWKS).
"""

from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any
from uuid import uuid4
from jose import jwt, JWTError, jwk
import bcrypt
import os
import logging
import httpx

from services.shared.auth.revocation import is_jti_revoked

logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

# JWT Settings — Phase 4.4 hardening: require_secret raises in
# production if the env var is unset or holds a known-bad placeholder.
from services.shared.config import require_secret

JWT_SECRET = require_secret("JWT_SECRET")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")  # HS256 for dev, RS256 for prod
JWT_ISSUER = os.getenv("JWT_ISSUER", "spectra-lab")
JWT_AUDIENCE = os.getenv("JWT_AUDIENCE", "spectra-lab-api")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "15"))
REFRESH_TOKEN_EXPIRE_DAYS = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))

# OIDC Settings (for production)
OIDC_ENABLED = os.getenv("OIDC_ENABLED", "false").lower() == "true"
OIDC_JWKS_URL = os.getenv("OIDC_JWKS_URL", "")
OIDC_ISSUER = os.getenv("OIDC_ISSUER", "")
# Audience for IdP-issued tokens. Per the OIDC spec an id_token's `aud` is
# the CLIENT ID, not our API audience — validating id_tokens against
# JWT_AUDIENCE rejected every spec-compliant IdP ("Invalid audience").
OIDC_AUDIENCE = os.getenv("OIDC_AUDIENCE", "") or os.getenv("OIDC_CLIENT_ID", "")

# Password hashing — direct bcrypt.
#
# We deliberately do NOT use passlib's CryptContext here. passlib 1.7.4's
# bcrypt backend runs a `detect_wrap_bug` self-test on first use that feeds a
# >72-byte secret to the bcrypt C extension; modern bcrypt raises
# "password cannot be longer than 72 bytes" instead of silently truncating,
# so the self-test throws and EVERY verify() 500s. Calling bcrypt directly
# (and truncating to 72 bytes ourselves, which is bcrypt's real limit) is
# both robust across bcrypt versions and one fewer fragile dependency. The
# on-disk hash format ($2b$, 60 chars) is identical, so hashes created by the
# old passlib path still verify.
_BCRYPT_MAX_BYTES = 72

# JWKS cache
_jwks_cache: Optional[Dict[str, Any]] = None
_jwks_cache_time: Optional[datetime] = None
JWKS_CACHE_TTL = timedelta(hours=1)

# ============================================================================
# Password Utilities
# ============================================================================


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify password against hash.

    Args:
        plain_password: Plain text password
        hashed_password: Bcrypt hash

    Returns:
        bool: True if password matches
    """
    if not hashed_password:
        return False
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8")[:_BCRYPT_MAX_BYTES],
            hashed_password.encode("utf-8"),
        )
    except (ValueError, TypeError):
        # Malformed hash or non-bcrypt input — treat as a failed match
        # rather than raising a 500 out of an auth check.
        return False


def hash_password(password: str) -> str:
    """
    Hash password using bcrypt.

    Args:
        password: Plain text password

    Returns:
        str: Bcrypt hash
    """
    return bcrypt.hashpw(password.encode("utf-8")[:_BCRYPT_MAX_BYTES], bcrypt.gensalt()).decode(
        "utf-8"
    )


# ============================================================================
# Token Generation
# ============================================================================


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Create JWT access token.

    Args:
        data: Payload dict (should include "sub" for user ID)
        expires_delta: Token expiration time

    Returns:
        str: Encoded JWT token

    Example:
        token = create_access_token(
            data={"sub": str(user.id), "org": str(user.org_id), "role": user.role}
        )
    """
    to_encode = data.copy()

    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)

    to_encode.update(
        {"exp": expire, "iat": datetime.now(timezone.utc), "iss": JWT_ISSUER, "aud": JWT_AUDIENCE}
    )
    # Unique token id → enables server-side revocation (logout, rotation).
    to_encode.setdefault("jti", str(uuid4()))
    # Explicit kind, so the pair is self-describing instead of "refresh is
    # labelled and access is whatever is left". Consumers deny
    # `type == "refresh"` (services/shared/db/deps.py).
    to_encode.setdefault("type", "access")

    encoded_jwt = jwt.encode(to_encode, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return encoded_jwt


def create_refresh_token(data: dict) -> str:
    """
    Create JWT refresh token (longer expiry).

    Args:
        data: Payload dict

    Returns:
        str: Encoded refresh token
    """
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)

    to_encode.update(
        {
            "exp": expire,
            "iat": datetime.now(timezone.utc),
            "iss": JWT_ISSUER,
            "aud": JWT_AUDIENCE,
            "type": "refresh",
        }
    )
    # Unique token id → the refresh endpoint revokes the OLD refresh token's
    # jti on rotation, closing the replay window a stateless rotation left open.
    to_encode.setdefault("jti", str(uuid4()))

    encoded_jwt = jwt.encode(to_encode, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return encoded_jwt


# ============================================================================
# Token Validation
# ============================================================================


def decode_token(token: str) -> Dict[str, Any]:
    """
    Decode and validate JWT token.

    Supports both dev mode (HS256) and production OIDC mode (RS256 with JWKS).

    Args:
        token: JWT token string

    Returns:
        dict: Decoded payload

    Raises:
        JWTError: If token invalid or expired
    """
    # Phase 6.6: with OIDC enabled, BOTH token families are in circulation —
    # the IdP's RS256 tokens (validated against its JWKS) AND the platform's
    # own HS256 pair, which /auth/callback mints after a successful SSO login
    # (org/role claims + jti revocation live there). The old all-or-nothing
    # routing sent everything to JWKS when OIDC was on, so the freshly minted
    # platform tokens failed validation (no `kid` header) and every API call
    # 401'd immediately after a "successful" SSO login.
    #
    # Route on the unverified header: RS256 IdP tokens always carry a `kid`;
    # platform HS256 tokens never do. Each branch still pins its own
    # algorithm + key independently, so this routing cannot be abused for
    # algorithm-confusion (an RS256 token sent down the HS256 branch fails
    # the shared-secret check, and vice versa).
    if OIDC_ENABLED:
        try:
            header = jwt.get_unverified_header(token)
        except JWTError:
            header = {}
        if header.get("kid"):
            return decode_oidc_token(token)
    return decode_dev_token(token)


def decode_dev_token(token: str) -> Dict[str, Any]:
    """
    Decode token in dev mode (HS256 with shared secret).

    Args:
        token: JWT token string

    Returns:
        dict: Decoded payload

    Raises:
        JWTError: If token invalid
    """
    try:
        payload = jwt.decode(
            token, JWT_SECRET, algorithms=[JWT_ALGORITHM], issuer=JWT_ISSUER, audience=JWT_AUDIENCE
        )
        # Server-side revocation: a structurally valid token whose jti has been
        # blacklisted (logout / refresh rotation) is rejected platform-wide —
        # analysis, lims and process_control all validate through this path.
        if is_jti_revoked(payload.get("jti")):
            raise JWTError("Token has been revoked")
        return payload
    except JWTError as e:
        logger.error(f"JWT decode error: {e}")
        raise


def decode_oidc_token(token: str, access_token: Optional[str] = None) -> Dict[str, Any]:
    """
    Decode token in OIDC mode (RS256 with JWKS).

    Fetches public keys from OIDC provider and validates signature.

    Args:
        token: JWT token string

    Returns:
        dict: Decoded payload

    Raises:
        JWTError: If token invalid
    """
    global _jwks_cache, _jwks_cache_time

    # Refresh JWKS cache if expired
    now = datetime.now(timezone.utc)
    if _jwks_cache is None or _jwks_cache_time is None or (now - _jwks_cache_time) > JWKS_CACHE_TTL:
        _jwks_cache = fetch_jwks()
        _jwks_cache_time = now

    # Decode header to get key ID
    unverified_header = jwt.get_unverified_header(token)
    kid = unverified_header.get("kid")

    if not kid:
        raise JWTError("Token missing 'kid' in header")

    # Find matching key
    def _find(jwks):
        for key in jwks.get("keys", []):
            if key.get("kid") == kid:
                return key
        return None

    key_data = _find(_jwks_cache)
    if not key_data:
        # Key rotation (or a restarted IdP) mints new kids before our TTL
        # expires — refresh ONCE on a miss instead of 401ing every request
        # until the cache ages out.
        _jwks_cache = fetch_jwks()
        _jwks_cache_time = now
        key_data = _find(_jwks_cache)

    if not key_data:
        raise JWTError(f"Key ID '{kid}' not found in JWKS")

    # Convert JWK to PEM
    public_key = jwk.construct(key_data)

    # Decode and validate. Audience: IdP tokens carry the OIDC client id
    # (id_tokens per spec; access tokens per the IdP's audience config) —
    # NOT our internal JWT_AUDIENCE, which only platform-minted HS256
    # tokens carry.
    try:
        # `access_token` enables at_hash verification on id_tokens (the IdP
        # binds the access token to the id_token; jose refuses to skip the
        # check when the claim is present).
        payload = jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            issuer=OIDC_ISSUER,
            audience=OIDC_AUDIENCE,
            access_token=access_token,
        )
        return payload
    except JWTError as e:
        logger.error(f"OIDC token validation failed: {e}")
        raise


def fetch_jwks() -> Dict[str, Any]:
    """
    Fetch JWKS from OIDC provider.

    Returns:
        dict: JWKS document

    Raises:
        Exception: If fetch fails
    """
    if not OIDC_JWKS_URL:
        raise Exception("OIDC_JWKS_URL not configured")

    try:
        response = httpx.get(OIDC_JWKS_URL, timeout=10.0)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Failed to fetch JWKS: {e}")
        raise Exception("Could not fetch OIDC public keys")


# ============================================================================
# Token Utilities
# ============================================================================


def create_token_pair(user_id: str, org_id: str, role: str, email: str) -> Dict[str, str]:
    """
    Create access + refresh token pair.

    Args:
        user_id: User UUID
        org_id: Organization UUID
        role: User role
        email: User email

    Returns:
        dict: {"access_token": ..., "refresh_token": ..., "token_type": "bearer"}
    """
    payload = {"sub": user_id, "org": org_id, "role": role, "email": email}

    access_token = create_access_token(payload)
    refresh_token = create_refresh_token({"sub": user_id, "org": org_id})

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    }


def refresh_access_token(refresh_token: str) -> Dict[str, str]:
    """
    Generate new access token from refresh token.

    Args:
        refresh_token: Valid refresh token

    Returns:
        dict: New token pair

    Raises:
        JWTError: If refresh token invalid
    """
    try:
        payload = decode_token(refresh_token)

        if payload.get("type") != "refresh":
            raise JWTError("Not a refresh token")

        user_id = payload.get("sub")
        org_id = payload.get("org")

        # In production, should fetch fresh user data from DB here
        # For now, reuse payload data
        new_access = create_access_token({"sub": user_id, "org": org_id})

        return {
            "access_token": new_access,
            "token_type": "bearer",
            "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        }
    except JWTError as e:
        logger.error(f"Refresh token invalid: {e}")
        raise


# ============================================================================
# Development Utilities
# ============================================================================


def generate_dev_token(
    user_id: str, org_id: str, role: str = "engineer", email: str = "dev@example.com"
) -> str:
    """
    Generate dev token for testing (without DB).

    Args:
        user_id: User UUID string
        org_id: Organization UUID string
        role: User role
        email: User email

    Returns:
        str: JWT token
    """
    return create_access_token({"sub": user_id, "org": org_id, "role": role, "email": email})


if __name__ == "__main__":
    # Test token generation
    import uuid

    user_id = str(uuid.uuid4())
    org_id = str(uuid.uuid4())

    tokens = create_token_pair(user_id, org_id, "engineer", "test@demo.lab")
    print("Access Token:", tokens["access_token"])
    print("\nRefresh Token:", tokens["refresh_token"])

    # Test decoding
    payload = decode_token(tokens["access_token"])
    print("\nDecoded Payload:", payload)

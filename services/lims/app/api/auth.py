"""
Authentication endpoints for the LIMS service.

This is the platform's single real login endpoint. It authenticates against
the shared `users` table (bcrypt-hashed passwords) and issues the canonical
platform JWT via `services.shared.auth.jwt` — the SAME token-minting code the
rest of the platform validates. That means one login here authorizes calls to
every service (analysis 8001, lims 8002, process_control 8003), because they
all decode the same `sub`/`org`/`iss`/`aud` claim shape with the same secret.

History / why this was rewritten (Phase 1 of the remediation plan):
The previous version held an in-memory ``DEMO_USERS`` dict with PLAINTEXT
passwords and fixed UUIDs (``00000000-…``), did a plaintext ``==`` compare,
and minted tokens whose ``sub`` pointed at users that were never persisted.
Every "successful" login therefore 401'd on the first protected request,
because the shared ``get_current_user`` looks the ``sub`` up in the DB and
found nothing. Login identity now == DB identity, by construction.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.security import OAuth2PasswordRequestForm
from jose import JWTError
from pydantic import BaseModel
from sqlalchemy.orm import Session

from services.shared.auth.jwt import create_token_pair, decode_token, verify_password
from services.shared.db.deps import get_current_user, get_db
from services.shared.db.models import User
from services.shared.middleware.rate_limit import login_limit
from services.shared.tenancy import with_admin_tenancy

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class RefreshRequest(BaseModel):
    refresh_token: str


def _authenticate(db: Session, email: str, password: str) -> Optional[User]:
    """Return the active user matching (email, password), or None.

    The ``users`` table is tenant-scoped under Postgres RLS, but login is a
    pre-auth operation: we don't yet know the caller's org, so the lookup runs
    in admin tenancy (RLS bypass) exactly like ``get_current_user`` does for
    its ``sub`` lookup. On SQLite (tests) ``with_admin_tenancy`` is a no-op.
    """
    with with_admin_tenancy(db):
        user = db.query(User).filter(User.email == email, User.is_active.is_(True)).first()
    if user is None:
        return None
    # OIDC users have no password_hash and cannot use password login.
    if not user.password_hash:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


@router.post("/login")
@login_limit
async def login(
    request: Request,
    response: Response,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    """Password login → JWT access + refresh token pair.

    Body is form-encoded (OAuth2 password grant): ``username`` (the email) and
    ``password``. On success returns the shared token pair; the ``sub`` claim
    is the caller's real DB user id, so every downstream service authorizes it.

    Demo credentials come from ``seed_demo.py`` (run as part of the boot flow):
      - admin@demo.lab    / admin123   (admin)
      - pi@demo.lab       / pi123      (pi)
      - engineer@demo.lab / eng123     (engineer)
      - tech@demo.lab     / tech123    (technician)
      - viewer@demo.lab   / view123    (viewer)
    """
    user = _authenticate(db, form_data.username, form_data.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return create_token_pair(
        user_id=str(user.id),
        org_id=str(user.organization_id),
        role=user.role.value,
        email=user.email,
    )


@router.post("/refresh")
async def refresh(body: RefreshRequest, db: Session = Depends(get_db)):
    """Exchange a valid refresh token for a fresh access + refresh pair.

    Enables silent session renewal: the web client calls this shortly before its
    15-minute access token expires, so an active user is never bounced to /login.

    Unlike the bare ``refresh_access_token`` helper (which re-emits an access
    token carrying only ``sub``/``org``), this re-validates the user against the
    DB (must still exist and be active) and mints a FULL token pair via
    ``create_token_pair`` — so ``role``/``email`` claims are present and the
    refresh token rotates, sliding the session window forward. A revoked or
    deactivated user can't refresh (the DB lookup fails → 401).
    """
    try:
        payload = decode_token(body.refresh_token)
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not a refresh token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed refresh token"
        )

    with with_admin_tenancy(db):
        user = db.query(User).filter(User.id == user_id, User.is_active.is_(True)).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive"
        )

    return create_token_pair(
        user_id=str(user.id),
        org_id=str(user.organization_id),
        role=user.role.value,
        email=user.email,
    )


@router.get("/me")
async def read_current_user(current_user: User = Depends(get_current_user)):
    """Return the authenticated user. Validates the bearer token for real
    (via the shared ``get_current_user`` dependency: signature + DB lookup +
    is_active + RLS tenant pin). 401s if the token is missing/invalid/revoked.
    """
    return {
        "id": str(current_user.id),
        "email": current_user.email,
        "name": current_user.name,
        "role": current_user.role.value,
        "organization_id": str(current_user.organization_id),
    }

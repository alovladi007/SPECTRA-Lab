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

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.security import OAuth2PasswordRequestForm
from jose import JWTError
from pydantic import BaseModel, Field
from sqlalchemy import delete
from sqlalchemy.orm import Session

from services.shared.auth.jwt import (
    create_token_pair,
    decode_token,
    hash_password,
    verify_password,
)
from services.shared.auth.lockout import (
    clear_failed_logins,
    is_locked_out,
    record_failed_login,
)
from services.shared.auth.revocation import is_jti_revoked, revoke_jti
from services.shared.db.deps import get_current_user, get_db
from services.shared.db.models import PasswordResetToken, User, UserSession
from services.shared.mailer import app_base_url, send_email
from services.shared.middleware.rate_limit import login_limit
from services.shared.tenancy import set_session_tenant, with_admin_tenancy

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

# Matches bootstrap_admin.py's floor — one policy everywhere.
MIN_PASSWORD_LEN = 12

RESET_TOKEN_TTL = timedelta(minutes=30)
INVITE_TOKEN_TTL = timedelta(days=7)
PASSWORD_CHANGED_AT = "password_changed_at_unix"


class RefreshRequest(BaseModel):
    refresh_token: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str = Field(min_length=1)


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=1)


def _hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _validate_new_password(pw: str) -> None:
    if len(pw) < MIN_PASSWORD_LEN:
        raise HTTPException(
            status_code=422,
            detail=f"Password must be at least {MIN_PASSWORD_LEN} characters",
        )


def issue_password_token(
    db: Session, user: User, *, purpose: Literal["reset", "invite", "email_change"] = "reset"
) -> str:
    """Issue a single-use link for password recovery, invitation or email confirmation.

    The raw token goes into the emailed link. The database stores its
    SHA-256 digest and the purpose each endpoint must check.
    """
    raw = secrets.token_urlsafe(32)
    ttl = INVITE_TOKEN_TTL if purpose == "invite" else RESET_TOKEN_TTL
    db.add(
        PasswordResetToken(
            organization_id=user.organization_id,
            user_id=user.id,
            token_hash=_hash_token(raw),
            purpose=purpose,
            expires_at=datetime.now(timezone.utc) + ttl,
        )
    )
    return raw


def _locked_active_user(db: Session, user_id: UUID, org_id: UUID) -> Optional[User]:
    """Serialize credential changes, metadata writes and refreshes for one account."""
    return (
        db.query(User)
        .filter(User.id == user_id, User.organization_id == org_id, User.is_active.is_(True))
        .with_for_update()
        .populate_existing()
        .first()
    )


def _replace_password(db: Session, user: User, password: str) -> None:
    """Commit the new password, refresh cutoff and session removal together.

    The caller holds the user lock. The cutoff also covers older tokens
    missing from the session ledger and survives revocation cache outages.
    Existing access tokens keep their normal short lifetime.
    """
    user.password_hash = hash_password(password)
    now = datetime.now(timezone.utc)
    user.extra_metadata = {**(user.extra_metadata or {}), PASSWORD_CHANGED_AT: int(now.timestamp())}
    removed = db.execute(
        delete(UserSession)
        .where(UserSession.user_id == user.id, UserSession.organization_id == user.organization_id)
        .returning(UserSession.refresh_jti, UserSession.expires_at)
    ).all()
    db.commit()
    # A failed transaction must leave previous sessions usable. Publish to
    # the shared revocation store only after the database commit succeeds.
    for jti, expiry in removed:
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        if expiry > now:
            revoke_jti(jti, expiry.timestamp())


def _refresh_allowed(db: Session, user: User, payload: dict) -> bool:
    # A refresh can wait on the user lock after the initial JWT check.
    jti = payload.get("jti")
    if is_jti_revoked(jti):
        return False
    cutoff = (user.extra_metadata or {}).get(PASSWORD_CHANGED_AT)
    if cutoff is None:
        return True
    issued = payload.get("iat")
    if type(issued) is not int or type(cutoff) is not int or issued < cutoff:
        return False
    if issued > cutoff:
        return True
    # JWT times have one-second precision. A matching row can only have
    # been recorded after the password transaction cleared the ledger.
    return (
        db.query(UserSession.id)
        .filter(
            UserSession.user_id == user.id,
            UserSession.organization_id == user.organization_id,
            UserSession.refresh_jti == jti,
            UserSession.expires_at > datetime.now(timezone.utc),
        )
        .first()
        is not None
    )


def _record_session(
    db: Session, request: Request, user: User, pair: dict, *, previous_jti: Optional[str] = None
) -> None:
    """Keep the account lock until the new session and any rotation commit.

    Ledger writes remain best effort. Without a row, a token from the
    exact second of a password change is ambiguous and cannot refresh.
    """
    try:
        payload = decode_token(pair["refresh_token"])
        if previous_jti:
            db.query(UserSession).filter(
                UserSession.user_id == user.id,
                UserSession.organization_id == user.organization_id,
                UserSession.refresh_jti == previous_jti,
            ).delete()
        db.add(
            UserSession(
                organization_id=user.organization_id,
                user_id=user.id,
                refresh_jti=payload.get("jti", ""),
                user_agent=(request.headers.get("user-agent") or "")[:400] or None,
                ip_address=(request.client.host if request.client else None),
                last_seen_at=datetime.now(timezone.utc),
                expires_at=datetime.fromtimestamp(payload["exp"], tz=timezone.utc),
            )
        )
        db.commit()
    except Exception:  # noqa: BLE001 - login must not fail on ledger writes
        db.rollback()


def _drop_session(db: Session, jti: "str | None") -> None:
    """Remove the ledger row for a rotated/revoked refresh jti."""
    if not jti:
        return
    try:
        db.query(UserSession).filter(UserSession.refresh_jti == jti).delete()
        db.commit()
    except Exception:  # noqa: BLE001
        db.rollback()


class LogoutRequest(BaseModel):
    # Optional: the client sends its refresh token so BOTH halves of the
    # session die at logout, not just the 15-minute access token.
    refresh_token: Optional[str] = None


def _authenticate(db: Session, email: str, password: str) -> Optional[User]:
    """Return the active user matching (email, password), or None.

    The ``users`` table is tenant-scoped under Postgres RLS, but login is a
    pre-auth operation: we don't yet know the caller's org, so the lookup runs
    in admin tenancy (RLS bypass) exactly like ``get_current_user`` does for
    its ``sub`` lookup. On SQLite (tests) ``with_admin_tenancy`` is a no-op.
    """
    with with_admin_tenancy(db):
        # A login using the old password must finish before the change
        # removes its session, or re-check against the new password.
        user = (
            db.query(User)
            .filter(User.email == email, User.is_active.is_(True))
            .with_for_update()
            .populate_existing()
            .first()
        )
    if user is None:
        return None
    # OIDC users have no password_hash and cannot use password login.
    if not user.password_hash:
        return None
    if not verify_password(password, user.password_hash):
        return None
    set_session_tenant(db, str(user.organization_id))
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
    # Account lockout (keyed on the submitted email whether or not it
    # exists — the 423 must not become an account-enumeration oracle).
    # Checked BEFORE password verification so a locked account rejects
    # even the correct password until the window passes.
    if is_locked_out(form_data.username):
        raise HTTPException(
            status_code=status.HTTP_423_LOCKED,
            detail=("Too many failed sign-in attempts. " "Try again later or reset your password."),
        )

    user = _authenticate(db, form_data.username, form_data.password)
    if user is None:
        record_failed_login(form_data.username)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    clear_failed_logins(form_data.username)

    pair = create_token_pair(
        user_id=str(user.id),
        org_id=str(user.organization_id),
        role=user.role.value,
        email=user.email,
    )
    _record_session(db, request, user, pair)
    return pair


@router.post("/refresh")
async def refresh(request: Request, body: RefreshRequest, db: Session = Depends(get_db)):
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

    try:
        user_id = UUID(str(payload.get("sub")))
        org_id = UUID(str(payload.get("org")))
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed refresh token"
        ) from None

    set_session_tenant(db, str(org_id))
    user = _locked_active_user(db, user_id, org_id)
    if user is None or not _refresh_allowed(db, user, payload):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired refresh token"
        )

    pair = create_token_pair(
        user_id=str(user.id),
        org_id=str(user.organization_id),
        role=user.role.value,
        email=user.email,
    )
    # True rotation: the OLD refresh token is revoked the moment its
    # replacement is issued. Without this, every superseded refresh token
    # stayed valid for its full 7-day window — a leaked one could mint
    # sessions long after the client had rotated past it.
    revoke_jti(payload.get("jti"), payload.get("exp"))
    _record_session(db, request, user, pair, previous_jti=payload.get("jti"))
    return pair


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    request: Request,
    body: Optional[LogoutRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Server-side logout: revoke the caller's tokens by jti.

    Before this endpoint existed, "logout" was purely client-side (localStorage
    cleared) — the access token stayed valid until exp and the refresh token
    for up to 7 days. Now both are blacklisted platform-wide (all three
    services validate through the shared decode path, which checks the jti).

    The access token is taken from the Authorization header (it just
    authenticated this request); the refresh token arrives in the body if the
    client has one. Invalid/expired refresh tokens are ignored — logout is
    idempotent and must not fail because half the session was already dead.
    """
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        try:
            payload = decode_token(auth_header[7:])
            revoke_jti(payload.get("jti"), payload.get("exp"))
        except JWTError:
            pass  # already invalid — nothing to revoke

    if body is not None and body.refresh_token:
        try:
            payload = decode_token(body.refresh_token)
            if payload.get("type") == "refresh":
                revoke_jti(payload.get("jti"), payload.get("exp"))
                _drop_session(db, payload.get("jti"))
        except JWTError:
            pass

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/forgot-password", status_code=status.HTTP_204_NO_CONTENT)
@login_limit
async def forgot_password(
    request: Request,
    body: ForgotPasswordRequest,
    db: Session = Depends(get_db),
):
    """Start self-service password recovery.

    ALWAYS returns 204, whether or not the email matches a user —
    anything else is an account-enumeration oracle. When it does match an
    active password-auth user, a 30-minute single-use token is created and
    the reset link is emailed (or logged, when SMTP is unconfigured — the
    dev flow reads the link from the lims log). Rate-limited like login:
    this endpoint sends email on attacker-controlled input.
    """
    with with_admin_tenancy(db):
        user = db.query(User).filter(User.email == body.email, User.is_active.is_(True)).first()
        # OIDC users have no password to reset — their IdP owns recovery.
        if user is not None and user.password_hash:
            raw = issue_password_token(db, user, purpose="reset")
            db.commit()
            send_email(
                to=user.email,
                subject="SPECTRA-Lab password reset",
                body_text=(
                    f"Hello {user.name},\n\n"
                    f"A password reset was requested for this address. The link below\n"
                    f"is valid for 30 minutes and can be used once:\n\n"
                    f"{app_base_url()}/reset-password?token={raw}\n\n"
                    f"If you did not request this, ignore this email — your password\n"
                    f"is unchanged."
                ),
            )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/reset-password", status_code=status.HTTP_204_NO_CONTENT)
@login_limit
async def reset_password(
    request: Request,
    body: ResetPasswordRequest,
    db: Session = Depends(get_db),
):
    """Set a new password with a valid reset/invite token.

    Invalid links share one error. The token, password and prior refresh
    sessions are updated together while holding the account and token locks.
    """
    _validate_new_password(body.new_password)
    invalid = HTTPException(status_code=400, detail="Invalid or expired reset token")
    with with_admin_tenancy(db):
        match = (
            db.query(PasswordResetToken, User)
            .join(User, User.id == PasswordResetToken.user_id)
            .filter(
                PasswordResetToken.token_hash == _hash_token(body.token),
                PasswordResetToken.purpose.in_(("reset", "invite")),
                PasswordResetToken.used_at.is_(None),
                PasswordResetToken.organization_id == User.organization_id,
                User.is_active.is_(True),
            )
            .with_for_update()
            .populate_existing()
            .first()
        )
    if match is None:
        raise invalid
    token, user = match
    now = datetime.now(timezone.utc)
    expiry = token.expires_at
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    # Invitations initialize a passwordless account. A reset requires an
    # existing local password and cannot convert an SSO-only account.
    if (
        expiry <= now
        or (token.purpose == "reset" and not user.password_hash)
        or (token.purpose == "invite" and user.password_hash)
    ):
        raise invalid
    set_session_tenant(db, str(user.organization_id))
    token.used_at = now
    _replace_password(db, user, body.new_password)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/change-password", status_code=status.HTTP_204_NO_CONTENT)
async def change_password(
    body: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Authenticated password change: verify the current password, set the
    new one. OIDC-only accounts (no password_hash) get an explicit 400 —
    their identity provider owns the password.
    """
    current_user = _locked_active_user(db, current_user.id, current_user.organization_id)
    if current_user is None:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    if not current_user.password_hash:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This account signs in via SSO and has no local password",
        )
    if not verify_password(body.current_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Current password is incorrect",
        )
    _validate_new_password(body.new_password)
    _replace_password(db, current_user, body.new_password)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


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

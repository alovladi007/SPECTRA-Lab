"""Self-service account endpoints (Phase 7c) — sessions + email change.

Sessions: the human-facing ledger written by login/refresh/logout in
auth.py (UserSession rows keyed by refresh jti). Listing and per-session
revocation live here. Refresh also checks the account's password change
time in auth.py.

Email change: password-verified, two-mail flow — the confirmation link
goes to the NEW address (proving control) while the old address gets a
courtesy notice. The pending address sits in users.extra_metadata until
confirmed; the token rides the shared password_reset_tokens table with
purpose='email_change'.
"""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from services.shared.auth.jwt import verify_password
from services.shared.auth.revocation import revoke_jti
from services.shared.db.deps import get_current_user, get_db
from services.shared.db.models import PasswordResetToken, User, UserSession
from services.shared.mailer import app_base_url, send_email
from services.shared.middleware.rate_limit import login_limit
from services.shared.tenancy import with_admin_tenancy

from .auth import _hash_token, _locked_active_user, issue_password_token

router = APIRouter(prefix="/api/auth", tags=["Account"])


class ChangeEmailRequest(BaseModel):
    new_email: str
    current_password: str


class ConfirmEmailRequest(BaseModel):
    token: str


@router.get("/sessions")
async def list_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """The caller's live sessions, most recently active first."""
    now = datetime.now(timezone.utc)
    rows = (
        db.query(UserSession)
        .filter(UserSession.user_id == current_user.id, UserSession.expires_at > now)
        .order_by(UserSession.last_seen_at.desc().nullslast())
        .all()
    )
    return [
        {
            "id": str(r.id),
            "created_at": r.created_at,
            "last_seen_at": r.last_seen_at,
            "expires_at": r.expires_at,
            "user_agent": r.user_agent,
            "ip_address": r.ip_address,
        }
        for r in rows
    ]


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Kill one of the caller's own sessions: blacklist its refresh jti
    (the authoritative kill) and drop the ledger row. Any outstanding
    15-minute access token on that session dies at its own exp."""
    row = (
        db.query(UserSession)
        .filter(UserSession.id == session_id, UserSession.user_id == current_user.id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    exp = row.expires_at
    exp_ts = (exp.replace(tzinfo=timezone.utc) if exp.tzinfo is None else exp).timestamp()
    revoke_jti(row.refresh_jti, exp_ts)
    db.delete(row)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/change-email", status_code=status.HTTP_204_NO_CONTENT)
async def change_email(
    body: ChangeEmailRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Start an email change: verify the password, stash the pending
    address, and send a 30-minute confirmation link to the NEW address."""
    # Both email endpoints merge account metadata. Reload it under the
    # password-change lock so a concurrent write cannot erase the cutoff.
    current_user = _locked_active_user(db, current_user.id, current_user.organization_id)
    if current_user is None:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    if not current_user.password_hash:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This account signs in via SSO; its email is managed by the IdP",
        )
    if not verify_password(body.current_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Current password is incorrect"
        )
    new_email = body.new_email.strip().lower()
    if "@" not in new_email[1:-1] or " " in new_email:
        raise HTTPException(status_code=422, detail="Not a valid email address")
    taken = (
        db.query(User)
        .filter(User.organization_id == current_user.organization_id, User.email == new_email)
        .first()
    )
    if taken is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists in your organization",
        )

    meta = dict(current_user.extra_metadata or {})
    meta["pending_email"] = new_email
    current_user.extra_metadata = meta
    raw = issue_password_token(db, current_user, purpose="email_change")
    db.commit()

    send_email(
        to=new_email,
        subject="Confirm your new SPECTRA-Lab email address",
        body_text=(
            f"Hello {current_user.name},\n\n"
            f"Confirm this address as your new SPECTRA-Lab sign-in email.\n"
            f"The link is valid for 30 minutes and can be used once:\n\n"
            f"{app_base_url()}/confirm-email?token={raw}\n\n"
            f"If you did not request this, ignore this email — nothing changes."
        ),
    )
    send_email(
        to=current_user.email,
        subject="SPECTRA-Lab: an email change was requested",
        body_text=(
            f"Hello {current_user.name},\n\n"
            f"A request was made to change this account's sign-in email to\n"
            f"{new_email}. If this wasn't you, change your password immediately."
        ),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/confirm-email", status_code=status.HTTP_204_NO_CONTENT)
@login_limit
async def confirm_email(
    request: Request,
    body: ConfirmEmailRequest,
    db: Session = Depends(get_db),
):
    """Complete an email change with the token sent to the new address.

    One generic 400 for unknown/expired/used tokens, mirroring the
    password-reset endpoint's stance.
    """
    now = datetime.now(timezone.utc)
    with with_admin_tenancy(db):
        token = (
            db.query(PasswordResetToken)
            .filter(
                PasswordResetToken.token_hash == _hash_token(body.token),
                PasswordResetToken.purpose == "email_change",
            )
            .first()
        )
        expires_at = token.expires_at if token else None
        if expires_at is not None and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if token is None or token.used_at is not None or expires_at < now:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired confirmation token",
            )
        user = _locked_active_user(db, token.user_id, token.organization_id)
        pending = (user.extra_metadata or {}).get("pending_email") if user else None
        if user is None or not pending:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired confirmation token",
            )
        user.email = pending
        meta = dict(user.extra_metadata or {})
        meta.pop("pending_email", None)
        user.extra_metadata = meta
        token.used_at = now
        db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)

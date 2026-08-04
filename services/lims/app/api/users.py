"""User-directory endpoints — list, invite, and administer org users.

Org-scoped (a user only ever sees their own org's directory). Backs the
System → Users & Roles page. Listing is open to any member; creating and
updating users is admin-only (Phase 7b — account lifecycle):

- POST /  invites a user: the account is created active with NO password;
  a 7-day single-use invite token is emailed as a set-password link (the
  same /reset-password page terminates both flows).
- PATCH /{id} updates name/role/is_active, with self-protection — an
  admin cannot demote or deactivate their own account, so an org can
  never lock out its last administrator by accident.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel, UUID4, field_validator
from datetime import datetime

from services.shared.db.deps import get_db, get_current_user, require_admin
from services.shared.db.models import User, UserRole
from services.shared.mailer import app_base_url, send_email

router = APIRouter(prefix="/api/users", tags=["users"])


class UserResponse(BaseModel):
    id: UUID4
    organization_id: UUID4
    email: str
    name: str
    role: str
    is_active: bool
    last_login: Optional[datetime]
    created_at: datetime

    class Config:
        from_attributes = True


class UserCreateRequest(BaseModel):
    # Plain str + a minimal shape check, NOT pydantic's EmailStr — that
    # type imports the email-validator package, which the lims image does
    # not ship (adding a dependency for one field isn't worth it; a bad
    # address just means the invite email won't deliver).
    email: str
    name: str
    role: UserRole = UserRole.VIEWER

    @field_validator("email")
    @classmethod
    def _email_shape(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v[1:-1] or " " in v:
            raise ValueError("not a valid email address")
        return v


class UserUpdateRequest(BaseModel):
    name: Optional[str] = None
    role: Optional[UserRole] = None
    is_active: Optional[bool] = None


@router.get("/", response_model=List[UserResponse])
def list_users(
    skip: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List users in the caller's organization (most-recent first)."""
    return (
        db.query(User)
        .filter(User.organization_id == current_user.organization_id)
        .order_by(User.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


@router.post("/", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(
    body: UserCreateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """Invite a user into the caller's organization (admin only).

    The account is created active with no password (password login is
    impossible until they set one); a 7-day invite token is emailed as a
    set-password link. Email is unique per org — a duplicate is 409.
    """
    exists = (
        db.query(User)
        .filter(
            User.organization_id == current_user.organization_id,
            User.email == body.email,
        )
        .first()
    )
    if exists is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email already exists in your organization",
        )

    user = User(
        organization_id=current_user.organization_id,
        email=body.email,
        name=body.name,
        role=body.role,
        password_hash=None,  # set via the invite link
        is_active=True,
    )
    db.add(user)
    db.flush()  # user.id for the token row

    # Relative import: this package is `app.api` inside the container and
    # `services.lims.app.api` in the repo-root test environment — a relative
    # import is the only spelling correct in both. Local (not module-level)
    # to keep the auth→users dependency one-directional at import time.
    from .auth import issue_password_token

    raw = issue_password_token(db, user, purpose="invite")
    db.commit()
    db.refresh(user)

    send_email(
        to=user.email,
        subject=f"You've been invited to SPECTRA-Lab by {current_user.name}",
        body_text=(
            f"Hello {user.name},\n\n"
            f"{current_user.name} ({current_user.email}) invited you to their\n"
            f"SPECTRA-Lab organization as {user.role.value}. Set your password\n"
            f"with the link below — it is valid for 7 days:\n\n"
            f"{app_base_url()}/reset-password?token={raw}&welcome=1\n\n"
            f"After setting a password, sign in at {app_base_url()}/login."
        ),
    )
    return user


@router.patch("/{user_id}", response_model=UserResponse)
def update_user(
    user_id: UUID4,
    body: UserUpdateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    """Update a user's name, role, or active flag (admin only, own org).

    Self-protection: an admin cannot demote or deactivate THEMSELVES —
    otherwise an org's only admin could brick its administration. Another
    admin can still do either to them.
    """
    user = (
        db.query(User)
        .filter(
            User.id == user_id,
            User.organization_id == current_user.organization_id,
        )
        .first()
    )
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    if user.id == current_user.id:
        if body.role is not None and body.role != UserRole.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="You cannot demote your own admin account",
            )
        if body.is_active is False:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="You cannot deactivate your own account",
            )

    if body.name is not None:
        user.name = body.name
    if body.role is not None:
        user.role = body.role
    if body.is_active is not None:
        user.is_active = body.is_active
    db.commit()
    db.refresh(user)
    return user

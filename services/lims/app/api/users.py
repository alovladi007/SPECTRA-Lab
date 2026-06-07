"""User-directory endpoint — list the users in the caller's organization.

Read-only, org-scoped (a user only ever sees their own org's directory). Backs
the System → Users & Roles page, which previously showed mock users.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel, UUID4
from datetime import datetime

from services.shared.db.deps import get_db, get_current_user
from services.shared.db.models import User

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

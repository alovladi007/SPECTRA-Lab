"""
LIMS API - Notifications (Phase 6.2).

Feeds the header dropdown: list the caller's notifications (org-wide rows
plus rows addressed to them), a real unread count, and mark-read /
mark-all-read. Org scoping is RLS through get_tenant_db; user addressing
is the one filter applied here (user_id IS NULL = org-wide).
"""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import UUID4, BaseModel
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from services.shared.db.deps import get_current_user, get_tenant_db
from services.shared.db.models import Notification, User

router = APIRouter(prefix="/api/notifications", tags=["notifications"])


class NotificationResponse(BaseModel):
    id: UUID4
    type: str
    severity: str
    title: str
    message: Optional[str] = None
    entity_type: Optional[str] = None
    entity_id: Optional[str] = None
    read_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


class NotificationList(BaseModel):
    notifications: List[NotificationResponse]
    unread_count: int


def _visible(query, user: User):
    """Org-wide rows plus rows addressed to this user (RLS already scoped the org)."""
    return query.filter(or_(Notification.user_id.is_(None), Notification.user_id == user.id))


@router.get("", response_model=NotificationList)
@router.get("/", response_model=NotificationList, include_in_schema=False)
def list_notifications(
    limit: int = Query(50, ge=1, le=200),
    unread_only: bool = Query(False),
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
) -> NotificationList:
    q = _visible(db.query(Notification), current_user)
    if unread_only:
        q = q.filter(Notification.read_at.is_(None))
    rows = q.order_by(Notification.created_at.desc()).limit(limit).all()
    unread = (
        _visible(db.query(func.count(Notification.id)), current_user)
        .filter(Notification.read_at.is_(None))
        .scalar()
    )
    return NotificationList(
        notifications=[NotificationResponse.model_validate(r) for r in rows],
        unread_count=unread or 0,
    )


@router.post("/{notification_id}/read", response_model=NotificationResponse)
def mark_read(
    notification_id: UUID4,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
) -> NotificationResponse:
    row = (
        _visible(db.query(Notification), current_user)
        .filter(Notification.id == notification_id)
        .first()
    )
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Notification not found")
    if row.read_at is None:
        row.read_at = datetime.utcnow()
        db.commit()
        db.refresh(row)
    return NotificationResponse.model_validate(row)


@router.post("/read-all")
def mark_all_read(
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
) -> dict:
    updated = (
        _visible(db.query(Notification), current_user)
        .filter(Notification.read_at.is_(None))
        .update({Notification.read_at: datetime.utcnow()}, synchronize_session=False)
    )
    db.commit()
    return {"marked_read": updated}

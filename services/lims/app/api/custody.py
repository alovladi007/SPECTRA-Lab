"""Chain-of-custody endpoints — record and list sample custody transfers.

Org-scoped over the existing CustodyEvent model (services/shared/db/models.py;
table created in migration 0001). Backs the LIMS Chain of Custody page, which
previously showed mock records.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel, UUID4
from datetime import datetime

from services.shared.db.deps import get_db, get_current_user, require_engineer_or_above
from services.shared.db.models import CustodyEvent, Sample, User

router = APIRouter(prefix="/api/custody", tags=["custody"])


class CustodyEventResponse(BaseModel):
    id: UUID4
    organization_id: UUID4
    sample_id: UUID4
    sample_name: Optional[str]
    from_user: Optional[str]
    to_user: str
    location: Optional[str]
    note: Optional[str]
    created_at: datetime


class CustodyEventCreate(BaseModel):
    sample_id: UUID4
    to_user: str
    from_user: Optional[str] = None
    location: Optional[str] = None
    note: Optional[str] = None


@router.get("/", response_model=List[CustodyEventResponse])
def list_custody_events(
    sample_id: Optional[UUID4] = Query(None, description="Filter to one sample"),
    skip: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List chain-of-custody events for the caller's org (most-recent first)."""
    query = db.query(CustodyEvent).filter(
        CustodyEvent.organization_id == current_user.organization_id
    )
    if sample_id:
        query = query.filter(CustodyEvent.sample_id == sample_id)
    rows = query.order_by(CustodyEvent.created_at.desc()).offset(skip).limit(limit).all()
    return [
        CustodyEventResponse(
            id=e.id,
            organization_id=e.organization_id,
            sample_id=e.sample_id,
            sample_name=(e.sample.name if e.sample else None),
            from_user=e.from_user,
            to_user=e.to_user,
            location=e.location,
            note=e.note,
            created_at=e.created_at,
        )
        for e in rows
    ]


@router.post("/", response_model=CustodyEventResponse, status_code=status.HTTP_201_CREATED)
def create_custody_event(
    body: CustodyEventCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Record a custody transfer for a sample in the caller's org.

    **Permissions**: engineer, pi, admin
    """
    sample = (
        db.query(Sample)
        .filter(
            Sample.id == body.sample_id,
            Sample.organization_id == current_user.organization_id,
        )
        .first()
    )
    if not sample:
        raise HTTPException(status_code=404, detail="Sample not found")

    event = CustodyEvent(
        organization_id=current_user.organization_id,
        sample_id=body.sample_id,
        from_user=body.from_user,
        to_user=body.to_user,
        location=body.location,
        note=body.note,
    )
    db.add(event)
    db.commit()
    db.refresh(event)
    return CustodyEventResponse(
        id=event.id,
        organization_id=event.organization_id,
        sample_id=event.sample_id,
        sample_name=sample.name,
        from_user=event.from_user,
        to_user=event.to_user,
        location=event.location,
        note=event.note,
        created_at=event.created_at,
    )

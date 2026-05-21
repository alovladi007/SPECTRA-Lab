"""HTTP API for the equipment tables (PR #36).

The EquipmentManager from #36 persists S6F11 collection events into
`equipment_events` and S5F1 alarms into `equipment_alarms` as they
arrive from connected fab tools. This router exposes those rows
plus the parent `equipment` table to the LIMS UI.

Endpoints
---------

GET  /api/v1/equipment
    List all equipment configured for the caller's org. Tenant-
    scoped via RLS; this query returns only what the session's
    org GUC is allowed to see.

GET  /api/v1/equipment/{id}
    One equipment row. 404 if not found / not visible under RLS
    (the two cases are indistinguishable on purpose — distinguishing
    leaks tenancy info).

GET  /api/v1/equipment/{id}/events?limit=&since=
    Recent CEID firings for this equipment. Newest-first. 100 default,
    1000 max. `since` filters to events after that ISO-8601 timestamp.

GET  /api/v1/equipment/{id}/alarms?active=&limit=
    Alarms for this equipment. `active=true` returns only currently-
    firing alarms (cleared_at IS NULL); `active=false` returns the
    historical trail; omit for both. Newest-first.

GET  /api/v1/equipment/active-alarms
    Convenience: all currently-active alarms across all the caller's
    equipment. The "what's broken right now" view for the fab floor.

Why no POST / PUT / DELETE
--------------------------
Equipment rows are created by the LIMS admin via a SQL seed (or a
future admin UI); we don't expose write paths from the operator-
facing API. Events + alarms are write-only from the EquipmentManager
service. The HTTP layer is read-only for v1.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from services.shared.db.deps import get_current_user, get_db
from services.shared.db.models import User

from ..models.equipment import Equipment, EquipmentAlarm, EquipmentEvent

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/equipment", tags=["equipment"])


# ---------------------------------------------------------------------------
# Pydantic response schemas
# ---------------------------------------------------------------------------


class EquipmentPayload(BaseModel):
    """Wire form of one Equipment row. Mirrors Equipment.to_payload()."""

    id: str
    name: str
    kind: str
    hsms_host: str
    hsms_port: int
    hsms_session_id: int
    hsms_role: str
    enabled: bool
    description: Optional[str]
    created_at: Optional[str]
    updated_at: Optional[str]


class EquipmentEventPayload(BaseModel):
    """One CEID firing. `reports` is the JSON dump persisted by the
    EquipmentManager — each entry is `{rptid, values}` where values
    are JSON-native (numbers, strings, hex for binary blobs)."""

    id: str
    equipment_id: str
    dataid: int
    ceid: int
    reports: List[dict]
    occurred_at: Optional[str]


class EquipmentAlarmPayload(BaseModel):
    """One alarm row. `is_active` is True when cleared_at is null —
    the alarm is still firing. `severity` is bits 6-0 of alcd (the
    SEMI E30 severity code, 1-7); the alarm-fired flag is bit 7
    which we don't surface separately."""

    id: str
    equipment_id: str
    alid: int
    alcd: int
    severity: int
    altx: str
    fired_at: Optional[str]
    cleared_at: Optional[str]
    is_active: bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("", response_model=List[EquipmentPayload])
def list_equipment(
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[EquipmentPayload]:
    """List all equipment visible to the caller's org under RLS.
    Sorted by name for stable rendering."""
    rows = db.query(Equipment).order_by(Equipment.name.asc()).all()
    return [EquipmentPayload(**r.to_payload()) for r in rows]


@router.get("/active-alarms", response_model=List[EquipmentAlarmPayload])
def list_active_alarms(
    limit: int = Query(default=100, ge=1, le=1000),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[EquipmentAlarmPayload]:
    """All currently-firing alarms across the caller's equipment.

    Mounted BEFORE `/{equipment_id}` in the router so the literal
    path takes priority over the UUID-shaped one (otherwise
    'active-alarms' would attempt to parse as a UUID and 422).

    Backed by the `ix_equipment_alarms_active` partial index on
    Postgres for fast lookup as the alarm history grows."""
    rows = (
        db.query(EquipmentAlarm)
        .filter(EquipmentAlarm.cleared_at.is_(None))
        .order_by(EquipmentAlarm.fired_at.desc())
        .limit(limit)
        .all()
    )
    return [EquipmentAlarmPayload(**r.to_payload()) for r in rows]


@router.get("/{equipment_id}", response_model=EquipmentPayload)
def get_equipment(
    equipment_id: UUID,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EquipmentPayload:
    """One equipment row. 404 covers both 'doesn't exist' and
    'exists but not visible under RLS' — the row genuinely doesn't
    exist from this session's perspective, so 403 would leak info."""
    row = db.query(Equipment).filter(Equipment.id == equipment_id).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"equipment {equipment_id} not found",
        )
    return EquipmentPayload(**row.to_payload())


@router.get("/{equipment_id}/events", response_model=List[EquipmentEventPayload])
def list_events(
    equipment_id: UUID,
    limit: int = Query(default=100, ge=1, le=1000),
    since: Optional[datetime] = Query(
        default=None, description="Lower bound on occurred_at (ISO-8601, inclusive)"
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[EquipmentEventPayload]:
    """Recent CEID firings for one equipment. Newest-first. Uses the
    `ix_equipment_events_eq_occurred` index for the time-ordered scan."""
    # Confirm the equipment exists (and is visible under RLS) so we
    # 404 cleanly rather than just returning [].
    if not db.query(Equipment).filter(Equipment.id == equipment_id).first():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"equipment {equipment_id} not found",
        )
    query = db.query(EquipmentEvent).filter(EquipmentEvent.equipment_id == equipment_id)
    if since is not None:
        query = query.filter(EquipmentEvent.occurred_at >= since)
    rows = query.order_by(EquipmentEvent.occurred_at.desc()).limit(limit).all()
    return [EquipmentEventPayload(**r.to_payload()) for r in rows]


@router.get("/{equipment_id}/alarms", response_model=List[EquipmentAlarmPayload])
def list_alarms(
    equipment_id: UUID,
    active: Optional[bool] = Query(
        default=None,
        description=(
            "true → only active (cleared_at IS NULL); false → only cleared; " "omit for both."
        ),
    ),
    limit: int = Query(default=100, ge=1, le=1000),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[EquipmentAlarmPayload]:
    """Alarms for one equipment, optionally filtered to active or cleared.
    Newest-first by fired_at."""
    if not db.query(Equipment).filter(Equipment.id == equipment_id).first():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"equipment {equipment_id} not found",
        )
    query = db.query(EquipmentAlarm).filter(EquipmentAlarm.equipment_id == equipment_id)
    if active is True:
        query = query.filter(EquipmentAlarm.cleared_at.is_(None))
    elif active is False:
        query = query.filter(EquipmentAlarm.cleared_at.is_not(None))
    rows = query.order_by(EquipmentAlarm.fired_at.desc()).limit(limit).all()
    return [EquipmentAlarmPayload(**r.to_payload()) for r in rows]

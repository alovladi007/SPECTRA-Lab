"""HTTP API for benchtop SCPI instruments.

Closes the loop: an authenticated HTTP request runs a real SCPI
operation (sweep, single-shot measurement, identity query) on a
configured instrument and returns the result. The same endpoint
works against simulated instruments (default for dev / CI) and
real hardware (when `SIMULATION_MODE=false` and a `VISA_ADDRESS`
is configured for the instrument).

Endpoints
---------

GET  /api/v1/instruments
    List configured instruments (id, kind, simulation flag).

GET  /api/v1/instruments/{id}/identity
    *IDN? of the named instrument. Used to verify connectivity.

POST /api/v1/instruments/{id}/iv-sweep
    Run a voltage sweep and return one MeasurementReading per step.
    Body: { start_v, stop_v, steps, settle_delay_s? }
    Auth: engineer-or-above (sweeps energize the output; require
    the same role tier that operates other process_control routes).

Authorization
-------------

All endpoints require a valid JWT (handled by `get_current_user`).
Mutating endpoints (anything that energizes an instrument) also
require the `require_engineer_or_above` RBAC guard. Listing /
identity is allowed for any authenticated user.

Persistence
-----------

For now the sweep result is returned inline only — not persisted to
a DB table. A follow-up adds an `iv_sweeps` table (with `organization_id`
under RLS like every other tenant-scoped table) so sweeps live in
the audit log + run history. Skipped here to keep this PR reviewable.

Failure modes surfaced as HTTP
------------------------------

  404 — instrument_id not registered
  502 — SCPI / transport error (instrument unreachable, timeout)
  500 — driver bug, unexpected exception
  403 — caller lacks the required role
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from services.shared.db.deps import get_current_user, get_db, require_engineer_or_above
from services.shared.db.models import User

from ..drivers.scpi import MeasurementReading, SCPIError
from ..instrument_registry import InstrumentRegistry, InstrumentSpec
from ..models.iv_sweep import IVSweep

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class InstrumentSummary(BaseModel):
    """One row in the GET /api/v1/instruments response."""

    id: str = Field(..., description="Stable instrument identifier")
    kind: str = Field(..., description="Driver kind (e.g. 'keithley_2400')")
    has_visa_address: bool = Field(
        ..., description="True iff a physical VISA address is configured"
    )


class IdentityResponse(BaseModel):
    instrument_id: str
    identity: str = Field(..., description="*IDN? string returned by the instrument")


class SweepRequest(BaseModel):
    start_v: float = Field(..., description="Starting voltage (V)")
    stop_v: float = Field(..., description="Ending voltage (V)")
    steps: int = Field(..., ge=2, le=1000, description="Number of sweep points")
    settle_delay_s: Optional[float] = Field(
        default=0.0, ge=0.0, le=10.0, description="Per-step settle time before reading"
    )


class ReadingPayload(BaseModel):
    voltage: float
    current: float
    resistance: Optional[float] = None
    power: float


class SweepResponse(BaseModel):
    instrument_id: str
    readings: List[ReadingPayload]
    duration_ms: float
    # ID of the persisted iv_sweeps row. Use this for GET /iv-sweeps/{id}
    # later if the operator wants to re-fetch or share the trace. None
    # only if persistence failed and the sweep result is in-memory-only.
    sweep_id: Optional[str] = None


class StoredSweep(BaseModel):
    """Persisted sweep as returned by GET /iv-sweeps/{id}."""

    id: str
    instrument_id: str
    status: str  # "completed" | "failed"
    start_v: float
    stop_v: float
    steps: int
    settle_delay_s: float
    readings: List[ReadingPayload]
    error_message: Optional[str]
    duration_ms: Optional[float]
    started_at: Optional[str]  # ISO-8601 UTC
    completed_at: Optional[str]


# ---------------------------------------------------------------------------
# Registry — singleton constructed at import time from env, same as the
# pattern used by the metrics setup. Tests inject a different registry
# via the FastAPI dependency-override mechanism.
# ---------------------------------------------------------------------------

_DEFAULT_REGISTRY = InstrumentRegistry.from_env()


def get_registry() -> InstrumentRegistry:
    """FastAPI dependency that returns the active InstrumentRegistry.

    Override in tests:
        app.dependency_overrides[get_registry] = lambda: my_test_registry
    """
    return _DEFAULT_REGISTRY


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _spec_to_summary(spec: InstrumentSpec) -> InstrumentSummary:
    return InstrumentSummary(
        id=spec.instrument_id,
        kind=spec.kind,
        has_visa_address=spec.visa_address is not None,
    )


def _reading_to_payload(r: MeasurementReading) -> ReadingPayload:
    return ReadingPayload(
        voltage=r.voltage,
        current=r.current,
        resistance=r.resistance,
        power=r.power,
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


router = APIRouter(prefix="/api/v1/instruments", tags=["instruments"])


@router.get("", response_model=List[InstrumentSummary])
def list_instruments(
    _user: User = Depends(get_current_user),
    registry: InstrumentRegistry = Depends(get_registry),
) -> List[InstrumentSummary]:
    """List configured instruments. Auth-required but no role gate."""
    return [_spec_to_summary(s) for s in registry.list_instruments()]


@router.get("/{instrument_id}/identity", response_model=IdentityResponse)
def get_identity(
    instrument_id: str,
    _user: User = Depends(get_current_user),
    registry: InstrumentRegistry = Depends(get_registry),
) -> IdentityResponse:
    """Return the *IDN? string. Use this to verify connectivity end-to-end."""
    if instrument_id not in registry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"instrument {instrument_id!r} not registered",
        )
    driver = None
    transport = None
    try:
        driver, transport = registry.connect(instrument_id)
        return IdentityResponse(instrument_id=instrument_id, identity=driver.identity())
    except SCPIError as exc:
        logger.warning("identity probe failed for %s: %s", instrument_id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"instrument {instrument_id} unreachable: {exc}",
        ) from exc
    finally:
        if transport is not None:
            transport.close()


def _persist_sweep(
    db: Session,
    *,
    user: User,
    instrument_id: str,
    request: SweepRequest,
    status_value: str,
    readings: List[MeasurementReading],
    error_message: Optional[str],
    duration_ms: float,
    started_at: datetime,
) -> Optional[IVSweep]:
    """Insert one iv_sweeps row. Returns the persisted IVSweep or None
    if the DB insert raises (logged; never propagates — a failed
    persistence shouldn't cause the operator to think the sweep itself
    failed)."""
    sweep = IVSweep(
        organization_id=user.organization_id,
        user_id=user.id,
        instrument_id=instrument_id,
        status=status_value,
        start_v=request.start_v,
        stop_v=request.stop_v,
        steps=request.steps,
        settle_delay_s=request.settle_delay_s or 0.0,
        readings=[_reading_to_payload(r).model_dump() for r in readings],
        error_message=error_message,
        duration_ms=duration_ms,
        started_at=started_at,
        completed_at=datetime.now(timezone.utc),
    )
    try:
        db.add(sweep)
        db.commit()
        db.refresh(sweep)
        return sweep
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "iv-sweep persistence failed (instrument=%s): %s — returning in-memory result",
            instrument_id,
            exc,
        )
        db.rollback()
        return None


@router.post(
    "/{instrument_id}/iv-sweep",
    response_model=SweepResponse,
)
def iv_sweep(
    instrument_id: str,
    request: SweepRequest,
    user: User = Depends(require_engineer_or_above),
    registry: InstrumentRegistry = Depends(get_registry),
    db: Session = Depends(get_db),
) -> SweepResponse:
    """Run an I-V sweep on the named instrument and return the readings.

    Persists the result to `iv_sweeps` (tenant-scoped via the
    `tenant_isolation` RLS policy installed by migration 0011). The
    `sweep_id` in the response is the durable handle; use it later
    with `GET /iv-sweeps/{sweep_id}` to refetch the same data.

    Safety: the underlying `Keithley2400.voltage_sweep` always
    disables the output on exit (even on exception). The transport
    is closed in this function's finally block. A crashing handler
    leaves the instrument in a safe state.
    """
    if instrument_id not in registry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"instrument {instrument_id!r} not registered",
        )

    transport = None
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    readings: List[MeasurementReading] = []
    error_message: Optional[str] = None
    status_value = "completed"
    try:
        driver, transport = registry.connect(instrument_id)
        readings = driver.voltage_sweep(
            start_v=request.start_v,
            stop_v=request.stop_v,
            steps=request.steps,
            settle_delay_s=request.settle_delay_s or 0.0,
        )
    except SCPIError as exc:
        # Capture for the persistence record, then re-raise as HTTP 502.
        logger.warning("iv-sweep failed for %s: %s", instrument_id, exc)
        status_value = "failed"
        error_message = str(exc)
        duration_ms_partial = (time.perf_counter() - started) * 1000.0
        _persist_sweep(
            db,
            user=user,
            instrument_id=instrument_id,
            request=request,
            status_value=status_value,
            readings=readings,
            error_message=error_message,
            duration_ms=duration_ms_partial,
            started_at=started_at,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"instrument {instrument_id} sweep failed: {exc}",
        ) from exc
    finally:
        if transport is not None:
            transport.close()

    duration_ms = (time.perf_counter() - started) * 1000.0
    sweep = _persist_sweep(
        db,
        user=user,
        instrument_id=instrument_id,
        request=request,
        status_value=status_value,
        readings=readings,
        error_message=None,
        duration_ms=duration_ms,
        started_at=started_at,
    )
    return SweepResponse(
        instrument_id=instrument_id,
        readings=[_reading_to_payload(r) for r in readings],
        duration_ms=duration_ms,
        sweep_id=(str(sweep.id) if sweep is not None else None),
    )


# ---------------------------------------------------------------------------
# GET /api/v1/instruments/iv-sweeps/{sweep_id}
# ---------------------------------------------------------------------------


@router.get("/iv-sweeps/{sweep_id}", response_model=StoredSweep)
def get_iv_sweep(
    sweep_id: UUID,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StoredSweep:
    """Fetch a previously-persisted sweep by id.

    Tenant isolation is handled by Postgres RLS: the session GUC
    is pinned to the user's organization by `get_current_user`,
    so this query physically cannot return another org's sweep —
    a sweep_id from a different org returns 404, not 403, because
    from this session's perspective the row doesn't exist.
    """
    sweep = db.query(IVSweep).filter(IVSweep.id == sweep_id).first()
    if sweep is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"iv-sweep {sweep_id} not found",
        )
    return StoredSweep(**sweep.to_payload())

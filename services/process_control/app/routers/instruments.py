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

from ..drivers.scpi import (
    MeasureFunction,
    MeasurementReading,
    SCPIError,
    Waveform,
)
from ..drivers.scpi.tektronix_afg_models import TEKTRONIX_AFG_MODELS
from ..instrument_registry import AGILENT_34461A_KIND, InstrumentRegistry, InstrumentSpec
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
# DMM measurement request / response — for the /measure endpoint
# ---------------------------------------------------------------------------

# Map driver MeasureFunction tokens to (driver-method-name, unit) tuples.
# Used by the /measure endpoint to dispatch on the requested function
# and to label the response with the correct SI unit.
_DMM_FUNCTION_DISPATCH = {
    MeasureFunction.VOLTAGE_DC: ("measure_voltage_dc", "V"),
    MeasureFunction.VOLTAGE_AC: ("measure_voltage_ac", "V"),
    MeasureFunction.CURRENT_DC: ("measure_current_dc", "A"),
    MeasureFunction.CURRENT_AC: ("measure_current_ac", "A"),
    MeasureFunction.RESISTANCE: ("measure_resistance", "Ω"),
    MeasureFunction.FREQUENCY: ("measure_frequency", "Hz"),
}

# Functions that take an explicit-range parameter. `measure_frequency`
# is auto-ranged only — passing a range to it would be a 400.
_DMM_RANGE_CAPABLE_FUNCTIONS = {
    MeasureFunction.VOLTAGE_DC,
    MeasureFunction.VOLTAGE_AC,
    MeasureFunction.CURRENT_DC,
    MeasureFunction.CURRENT_AC,
    MeasureFunction.RESISTANCE,
}


class MeasurementRequest(BaseModel):
    """Body of POST /api/v1/instruments/{id}/measure.

    `function` is one of the canonical DMM functions (V/A in DC or AC,
    resistance 2-wire or 4-wire, frequency). `range_value` is the
    optional explicit range — when omitted, the DMM auto-ranges.

    `four_wire` switches the resistance measurement to 4-wire (Kelvin)
    sensing. Required for low-resistance / lead-resistance-sensitive
    measurements (sheet resistance, low-Rcontact). Ignored for any
    function other than RESISTANCE.
    """

    function: MeasureFunction = Field(
        ..., description="What to measure: voltage_dc, current_dc, resistance, etc."
    )
    range_value: Optional[float] = Field(
        default=None,
        description="Explicit measurement range. None for auto-range.",
    )
    four_wire: bool = Field(
        default=False,
        description="Use 4-wire (Kelvin) sensing. Only applies to resistance.",
    )


class MeasurementResponse(BaseModel):
    """Response of the /measure endpoint.

    `value` is the measurement in SI units; `unit` is the human-readable
    label ("V", "A", "Ω", "Hz") for UI rendering. `duration_ms` is wall-
    clock time including connect + measure + close — useful for surfacing
    slow instruments in the LIMS.
    """

    instrument_id: str
    function: str  # the same MeasureFunction token from the request
    value: float
    unit: str
    duration_ms: float
    timestamp: str  # ISO-8601 UTC of when the measurement completed


# ---------------------------------------------------------------------------
# AFG source request / response — for the /source endpoint
# ---------------------------------------------------------------------------

# Hard cap on `duration_s` for the synchronous /source endpoint. The
# handler blocks the worker for the requested duration, so we don't
# let it tie up a request thread for longer than this. Longer-running
# stimulus belongs in a job-pattern endpoint (future PR).
_MAX_SOURCE_DURATION_S = 10.0


class SourceRequest(BaseModel):
    """Body of POST /api/v1/instruments/{id}/source.

    Configures the AFG and energizes its output. If `duration_s` is set
    (and > 0), the handler waits that long, then disables the output
    before returning — useful for short calibration / verification
    pulses. If `duration_s` is None, the output remains enabled after
    the response returns (operator stops it with a separate request
    or the next /source call reconfigures).

    Note on simulators vs real hardware: the simulator is constructed
    fresh per connect, so its "output stays on" state evaporates between
    requests. Real instruments hold state across disconnects, so a
    `duration_s=None` configuration actually persists on the bench.
    """

    waveform: Waveform = Field(..., description="Waveform shape")
    frequency_hz: float = Field(..., gt=0.0, description="Output frequency (Hz)")
    amplitude: float = Field(
        ..., ge=0.0, description="Output amplitude in the configured unit (default Vpp)"
    )
    offset_v: float = Field(default=0.0, description="DC offset (V)")
    duty_cycle_percent: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Duty cycle for SQUARE waveforms (1-99%)",
    )
    burst_cycles: Optional[int] = Field(
        default=None,
        ge=1,
        description="Cycles per burst (None for continuous)",
    )
    duration_s: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=_MAX_SOURCE_DURATION_S,
        description=(
            f"How long to keep the output on (seconds). None or 0 = leave "
            f"output enabled after response returns. Capped at "
            f"{_MAX_SOURCE_DURATION_S}s; longer stimulus needs a job-pattern "
            f"endpoint."
        ),
    )


class SourceResponse(BaseModel):
    """Response of the /source endpoint.

    Echoes back the configured settings + reports whether the output
    is left energized after the request returns. Operators / UIs use
    `output_left_on` to decide whether they need to call /source again
    with different parameters or wait for a future stop endpoint.
    """

    instrument_id: str
    waveform: str
    frequency_hz: float
    amplitude: float
    offset_v: float
    duty_cycle_percent: Optional[float]
    burst_cycles: Optional[int]
    duration_ms: float
    output_left_on: bool
    timestamp: str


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


@router.post(
    "/{instrument_id}/measure",
    response_model=MeasurementResponse,
)
def measure(
    instrument_id: str,
    request: MeasurementRequest,
    user: User = Depends(require_engineer_or_above),
    registry: InstrumentRegistry = Depends(get_registry),
) -> MeasurementResponse:
    """Run a single-shot DMM measurement and return the value.

    Only applies to DMM kinds (today: `agilent_34461a`). SMU kinds (any
    Keithley 2400-family or Keysight B2900-family) don't expose a
    single-value measurement abstraction — they always return V+I as
    a pair, which is the IV-sweep endpoint's domain. An SMU asked to
    /measure returns 400.

    Auth: engineer-or-above. A DMM is read-only on the DUT (no source
    energization), but bench instruments are shared lab resources;
    matching the SMU sweep's gate keeps the role surface uniform.
    Future read-only "monitoring" endpoints (continuous logging) can
    relax to viewer-or-above if the use case warrants.
    """
    if instrument_id not in registry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"instrument {instrument_id!r} not registered",
        )

    spec = registry.get_spec(instrument_id)
    if spec.kind != AGILENT_34461A_KIND:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"instrument {instrument_id!r} (kind={spec.kind}) does not "
                f"support /measure; this endpoint is for DMMs only. Use "
                f"/iv-sweep for SMU kinds."
            ),
        )

    if request.function not in _DMM_FUNCTION_DISPATCH:
        # Should be unreachable via the Pydantic enum, but defense-in-depth
        # in case the enum is extended without updating the dispatch table.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"unsupported measurement function: {request.function}",
        )

    method_name, unit = _DMM_FUNCTION_DISPATCH[request.function]

    if request.range_value is not None and request.function not in _DMM_RANGE_CAPABLE_FUNCTIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"function {request.function.value!r} does not accept an "
                f"explicit range; auto-range only"
            ),
        )

    transport = None
    started = time.perf_counter()
    try:
        driver, transport = registry.connect(instrument_id)
        # Switch to the 4-wire variant for resistance when requested.
        # Keeps the API surface single-method-per-function while letting
        # the operator opt into Kelvin sensing per-measurement.
        if request.function == MeasureFunction.RESISTANCE and request.four_wire:
            method_name = "measure_resistance_4w"
        method = getattr(driver, method_name)

        if request.function in _DMM_RANGE_CAPABLE_FUNCTIONS and request.range_value is not None:
            # All range-capable methods accept a single positional float.
            value = method(request.range_value)
        else:
            value = method()
    except SCPIError as exc:
        logger.warning("measure failed for %s: %s", instrument_id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"instrument {instrument_id} measurement failed: {exc}",
        ) from exc
    finally:
        if transport is not None:
            transport.close()

    duration_ms = (time.perf_counter() - started) * 1000.0
    return MeasurementResponse(
        instrument_id=instrument_id,
        function=request.function.value,
        value=float(value),
        unit=unit,
        duration_ms=duration_ms,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@router.post(
    "/{instrument_id}/source",
    response_model=SourceResponse,
)
def source(
    instrument_id: str,
    request: SourceRequest,
    user: User = Depends(require_engineer_or_above),
    registry: InstrumentRegistry = Depends(get_registry),
) -> SourceResponse:
    """Configure the AFG and energize its output.

    Only applies to AFG kinds (today: `tektronix_afg310xx` family). SMU
    and DMM kinds asked to /source return 400 with a hint pointing at
    the right endpoint (/iv-sweep or /measure).

    Behavior:
      - Configures waveform / frequency / amplitude / offset / (duty
        cycle for SQUARE) / (burst for N-cycle gated output).
      - Enables the output.
      - If `duration_s` is set and > 0, waits that long, then disables
        the output before returning. Useful for short calibration pulses.
      - If `duration_s` is None or 0, leaves the output enabled.

    Safety: on any exception during configuration, the output is
    disabled in the finally block before the transport closes. On the
    real instrument, an output-on AFG persists across HTTP requests —
    use /source again with new parameters, or rely on the AFG's own
    stop button (a future /source/stop endpoint).
    """
    if instrument_id not in registry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"instrument {instrument_id!r} not registered",
        )

    spec = registry.get_spec(instrument_id)
    if spec.kind not in TEKTRONIX_AFG_MODELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"instrument {instrument_id!r} (kind={spec.kind}) does not "
                f"support /source; this endpoint is for function generators "
                f"only. Use /iv-sweep for SMUs or /measure for DMMs."
            ),
        )

    transport = None
    started = time.perf_counter()
    output_left_on = False
    try:
        driver, transport = registry.connect(instrument_id)
        # Configure first (output still OFF from initialize()), then
        # enable. Two-phase keeps the bench safe in case configuration
        # raises — the output never energizes with a half-applied config.
        driver.set_waveform(request.waveform)
        driver.set_frequency(request.frequency_hz)
        driver.set_amplitude(request.amplitude)
        driver.set_offset(request.offset_v)
        if request.duty_cycle_percent is not None:
            driver.set_duty_cycle(request.duty_cycle_percent)
        if request.burst_cycles is not None:
            driver.enable_burst(request.burst_cycles)

        driver.enable_output()
        if request.duration_s is not None and request.duration_s > 0:
            time.sleep(request.duration_s)
            driver.disable_output()
            output_left_on = False
        else:
            output_left_on = True
    except SCPIError as exc:
        # Best-effort output-off on SCPI failure — don't leave a partially-
        # configured AFG energized.
        if transport is not None:
            try:
                # `driver` may not be bound if connect() itself raised.
                driver.disable_output()  # type: ignore[possibly-undefined]
            except Exception:  # noqa: BLE001
                pass
        logger.warning("source failed for %s: %s", instrument_id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"instrument {instrument_id} source failed: {exc}",
        ) from exc
    finally:
        if transport is not None:
            transport.close()

    duration_ms = (time.perf_counter() - started) * 1000.0
    return SourceResponse(
        instrument_id=instrument_id,
        waveform=request.waveform.value,
        frequency_hz=request.frequency_hz,
        amplitude=request.amplitude,
        offset_v=request.offset_v,
        duty_cycle_percent=request.duty_cycle_percent,
        burst_cycles=request.burst_cycles,
        duration_ms=duration_ms,
        output_left_on=output_left_on,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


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

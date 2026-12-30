"""Celery tasks for simulated CVD runs and report exports.

A simulation is never routed to the instrument registry's hardware. The registry
identifies the run and serializes claims across processes. Each run constructs
a new local simulator from its approved recipe.
"""

import asyncio
import logging
import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import UUID, uuid4

from celery import Task
from fastapi import HTTPException
from sqlalchemy import or_, select

from services.shared.db.base import SessionLocal
from services.shared.tenancy import set_session_tenant

from ..models.cvd import CVDResult, CVDRun, CVDTelemetry, EnergyMode, RunStatus
from ..routers.cvd_queue import PENDING, check_run_inputs, queued_runs
from .celery_app import app

# services/shared is on PYTHONPATH inside containers via the volume mount;
# add a fallback for native dev / unit tests run outside the container.
_SHARED = Path(__file__).resolve().parents[3] / "shared"
if _SHARED.exists() and str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

try:
    from services.shared.storage import (  # type: ignore
        ObjectStoreError,
        get_object_store,
        is_enabled as object_store_enabled,
    )
except Exception:  # pragma: no cover
    try:
        from storage import (  # type: ignore
            ObjectStoreError,
            get_object_store,
            is_enabled as object_store_enabled,
        )
    except Exception:  # pragma: no cover
        ObjectStoreError = RuntimeError  # type: ignore
        get_object_store = None  # type: ignore

        def object_store_enabled() -> bool:
            return False


def _maybe_upload_export(local_path: str, key: str, content_type: str) -> Optional[str]:
    """Upload ``local_path`` to ``s3://.../{key}`` and return a presigned URL.

    Returns ``None`` (caller falls back to the local path) when:
      * object storage is not enabled (no MINIO/AWS env), or
      * the upload itself fails — failure is logged, never raised.
    """
    if not object_store_enabled() or get_object_store is None:
        return None
    try:
        store = get_object_store()
        store.ensure_bucket()
        store.upload_file(local_path, key, content_type=content_type)
        return store.presigned_url(key, expiry_seconds=7 * 24 * 3600)
    except ObjectStoreError as exc:
        logger.warning("Export upload failed for %s: %s", key, exc)
        return None


logger = logging.getLogger(__name__)

# ============================================================================
# Base Task Class
# ============================================================================


class CVDTask(Task):
    """Base task with error handling and logging"""

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """Handler for task failure"""
        logger.error(f"Task {self.name} [{task_id}] failed: {exc}")
        logger.error(f"Exception info: {einfo}")

    def on_success(self, retval, task_id, args, kwargs):
        """Handler for task success"""
        outcome = retval.get("status") if isinstance(retval, dict) else None
        logger.info("Task %s [%s] returned %s", self.name, task_id, outcome or "no status")

    def on_retry(self, exc, task_id, args, kwargs, einfo):
        """Handler for task retry"""
        logger.warning(f"Task {self.name} [{task_id}] retrying: {exc}")


@contextmanager
def _transaction(org_id: UUID):
    """One short transaction per claim, telemetry flush, or state transition.

    The synchronous Celery process never shares a session with another task or
    carries one across a simulator await. Reapply RLS even on error recovery.
    """
    with SessionLocal() as db, db.begin():
        set_session_tenant(db, str(org_id))
        yield db


@dataclass(frozen=True)
class Simulation:
    run_id: UUID
    org_id: UUID
    task_id: str
    instrument_id: UUID
    run_number: str
    material: str
    energy: EnergyMode
    recipe: dict


def _status(run_id, status, *, skipped=False, duration=None):
    return {
        "run_id": str(run_id),
        "status": status,
        "success": status == RunStatus.SUCCEEDED.value,
        "duration_s": duration,
        "skipped": skipped,
    }


def _has_result(db, run):
    return (
        db.scalar(
            select(CVDResult.id).where(
                CVDResult.cvd_run_id == run.id, CVDResult.org_id == run.org_id
            )
        )
        is not None
    )


def _claim(run_id: UUID, org_id: UUID, task_id: str) -> Simulation | dict:
    """Only the worker winning the queued-to-running transition can simulate."""
    with _transaction(org_id) as db:
        run = db.scalar(
            select(CVDRun).where(CVDRun.id == run_id, CVDRun.org_id == org_id).with_for_update()
        )
        if run is None:
            return _status(run_id, "not_found", skipped=True)
        # A delivery can beat the API's broker receipt, or be redelivered after
        # completion. A different task cannot take over an existing batch.
        if run.celery_task_id is not None and run.celery_task_id != task_id:
            return _status(run_id, "different_task", skipped=True)
        if run.status != RunStatus.QUEUED:
            return _status(run_id, run.status.value, skipped=True, duration=run.duration_seconds)
        if run.celery_task_id is None and run.error_code != PENDING:
            return _status(run_id, "unassigned", skipped=True)

        run.celery_task_id = task_id
        try:
            recipe, mode, material = check_run_inputs(db, run, org_id, claiming=True)
            if run.start_time is not None or run.end_time is not None:
                raise HTTPException(409, "Queued run has an existing start or finish time")
            if _has_result(db, run):
                raise HTTPException(409, "A result already exists for this run")
            if run.custom_metadata is not None and not isinstance(run.custom_metadata, dict):
                raise HTTPException(409, "Invalid run metadata")
        except HTTPException as exc:
            run.status = RunStatus.BLOCKED
            run.error_code = "CVD_SIMULATION_BLOCKED"
            run.error_message = exc.detail
            return _status(run.id, run.status.value)

        # Snapshot the approved settings while the recipe is locked. Only a
        # detached value object crosses the transaction boundary.
        plan = Simulation(
            run_id=run_id,
            org_id=org_id,
            task_id=task_id,
            instrument_id=run.instrument_id,
            run_number=run.run_number,
            material=material,
            energy=mode.energy_mode,
            recipe={
                "id": str(recipe.id),
                "name": recipe.name,
                "temperature_profile": recipe.temperature_profile,
                "gas_flows": recipe.gas_flows,
                "pressure_profile": recipe.pressure_setpoints,
                "plasma_settings": recipe.plasma_settings,
                "recipe_steps": recipe.recipe_steps,
            },
        )
        run.status = RunStatus.RUNNING
        run.start_time = datetime.now(timezone.utc)
        run.error_code = run.error_message = None
        run.custom_metadata = {**(run.custom_metadata or {}), "execution_source": "simulated"}
        return plan


def _owned_run(db, plan):
    """Reload under lock, including changes made during a long simulation."""
    return db.scalar(
        select(CVDRun)
        .where(
            CVDRun.id == plan.run_id,
            CVDRun.org_id == plan.org_id,
            CVDRun.celery_task_id == plan.task_id,
            CVDRun.status == RunStatus.RUNNING,
        )
        .with_for_update()
    )


def _block_pending(identifiers, org_id, task_id):
    """An interrupted batch must not leave its unscheduled tail permanently queued."""
    if not identifiers:
        return
    with _transaction(org_id) as db:
        db.execute(
            queued_runs(org_id, identifiers)
            .where(
                or_(
                    CVDRun.celery_task_id == task_id,
                    (CVDRun.celery_task_id.is_(None)) & (CVDRun.error_code == PENDING),
                )
            )
            .values(
                status=RunStatus.BLOCKED,
                celery_task_id=task_id,
                error_code="CVD_BATCH_INTERRUPTED",
                error_message="Simulation batch interrupted. Review preceding run records.",
            )
        )


def _utc(timestamp):
    # Simulator timestamps are UTC, including its older offset-naive readings.
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def _finish(plan: Simulation, measurements: tuple[float, float] | None):
    """Commit the simulated result, provenance and status atomically, exactly once."""
    with _transaction(plan.org_id) as db:
        run = _owned_run(db, plan)
        if run is None:
            return _status(plan.run_id, "claim_lost", skipped=True)
        run.end_time = datetime.now(timezone.utc)
        run.duration_seconds = (run.end_time - _utc(run.start_time)).total_seconds()
        if measurements is None:
            run.status = RunStatus.FAILED
            run.error_code = "CVD_SIMULATION_FAILED"
            run.error_message = "CVD simulation did not complete. Review the worker log."
        else:
            if _has_result(db, run):
                raise ValueError("An existing CVD result cannot be overwritten")
            thickness, uniformity = measurements
            if not math.isfinite(thickness) or not math.isfinite(uniformity):
                raise ValueError("Non-finite CVD simulation result")
            result_id = uuid4()
            run.custom_metadata = {
                **(run.custom_metadata or {}),
                "result_provenance": {"result_id": str(result_id), "source": "simulated"},
            }
            # Attach the row through the one-to-one relationship. The audit
            # listener can then snapshot it without reloading the just-flushed
            # result into the identity map a second time.
            run.result = CVDResult(
                id=result_id,
                cvd_run_id=plan.run_id,
                org_id=plan.org_id,
                film_material=plan.material,
                thickness_mean_nm=thickness,
                thickness_uniformity_pct=uniformity,
            )
            run.status = RunStatus.SUCCEEDED
        return _status(run.id, run.status.value, duration=run.duration_seconds)


def _new_simulator(plan: Simulation):
    """Only concrete in-memory models are eligible, never a cached tool or driver."""
    if plan.energy == EnergyMode.THERMAL:
        from ..simulators.lpcvd_thermal import LPCVDThermalSimulator as Simulator
    elif plan.energy == EnergyMode.PLASMA:
        from ..simulators.pecvd_plasma import PECVDPlasmaSimulator as Simulator
    else:
        raise ValueError("Unsupported CVD simulation mode")
    model = Simulator(
        tool_id=plan.instrument_id,
        tool_name=f"CVD-Simulation-{plan.run_id}",
        material=plan.material,
    )
    if model.simulation_mode is not True or model.hardware is not None:
        raise RuntimeError("CVD simulation requires an isolated model")
    return model


def _telemetry_row(plan, point):
    pressures = point.pressures or {}
    chamber_pa = pressures.get("chamber")
    plasma = point.plasma_parameters or {}
    return CVDTelemetry(
        cvd_run_id=plan.run_id,
        org_id=plan.org_id,
        ts=_utc(point.timestamp),
        temperature_zones_c=point.temperatures,
        chamber_pressure_torr=chamber_pa / 133.322 if chamber_pa is not None else None,
        gas_flows_sccm=point.gas_flows,
        rf_power_w=plasma.get("rf_power_w"),
        rf_reflected_w=plasma.get("reflected_power_w"),
        dc_bias_v=plasma.get("dc_bias_v"),
        other_signals={
            "source": "simulated",
            "pressures_pa": pressures,
            "plasma_parameters": point.plasma_parameters,
            "rotation_speed_rpm": point.rotation_speed_rpm,
        },
    )


async def _simulate(plan: Simulation) -> tuple[float, float] | None:
    from ..tools.base import ToolState

    model = _new_simulator(plan)
    if not await model.initialize_hardware() or not await model.set_state(ToolState.IDLE):
        raise RuntimeError("Simulator initialization failed")

    buffer = []
    write_error = None

    def flush():
        if buffer:
            with _transaction(plan.org_id) as db:
                if _owned_run(db, plan) is None:
                    raise RuntimeError("Simulation no longer owns the run")
                db.add_all(buffer)
            buffer.clear()

    async def record(point):
        nonlocal write_error
        if write_error is not None:
            return
        try:
            buffer.append(_telemetry_row(plan, point))
            if len(buffer) >= 10:
                flush()
        except Exception as exc:
            # The simulator logs and suppresses subscriber errors. Preserve the
            # first failure so a partial history cannot be marked successful.
            write_error = exc

    success = await model.execute_recipe(plan.recipe, plan.run_id, record)
    if write_error is not None:
        raise write_error
    flush()
    if not success:
        return None
    return float(model.get_film_thickness()), float(model.get_uniformity())


def _notify(plan, outcome):
    """An optional notification can never reverse a committed result."""
    try:
        from services.shared.notify import notify_org

        success = outcome["success"]
        notify_org(
            plan.org_id,
            type="run_completed" if success else "run_failed",
            severity="success" if success else "warning",
            title=f"CVD simulation {plan.run_number} {'completed' if success else 'failed'}",
            message=f"Duration {outcome['duration_s']:.0f}s",
            entity_type="cvd_run",
            entity_id=str(plan.run_id),
        )
    except Exception:
        logger.exception("Unable to notify about CVD simulation %s", plan.run_id)


async def _execute_cvd_run_async(run_id: UUID, org_id: UUID, task_id: str) -> dict:
    plan = _claim(run_id, org_id, task_id)
    if not isinstance(plan, Simulation):
        return plan
    try:
        measurements = await _simulate(plan)
        outcome = _finish(plan, measurements)
    except (Exception, asyncio.CancelledError):
        # The failed transaction has already rolled back. Reopen a fresh,
        # tenant-scoped transaction and never alter another worker's state.
        logger.exception("CVD simulation failed for %s", run_id)
        try:
            _finish(plan, None)
        except Exception:
            logger.exception("Unable to persist CVD failure for %s", run_id)
        raise
    if not outcome["skipped"]:
        _notify(plan, outcome)
    return outcome


async def _execute_batch(identifiers: list[UUID], org_id: UUID, task_id: str) -> dict:
    """One broker delivery preserves wafer order, regardless of worker concurrency."""
    if not task_id or not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("A task ID and distinct CVD run IDs are required")
    outcomes = []
    for position, run_id in enumerate(identifiers):
        try:
            result = await _execute_cvd_run_async(run_id, org_id, task_id)
        except (Exception, asyncio.CancelledError):
            # Include this run in case failure preceded the claim. The update
            # only touches queued records, so it cannot replace a finished run.
            try:
                _block_pending(identifiers[position:], org_id, task_id)
            except Exception:
                logger.exception("Could not mark the CVD batch interruption")
            raise
        outcomes.append(result)
        if not result["success"]:
            # A duplicate delivery seeing a live claim must leave the original
            # worker and its remaining wafers untouched.
            if result["status"] in ("blocked", "aborted", "failed", "claim_lost", "not_found"):
                _block_pending(identifiers[position + 1 :], org_id, task_id)
            break
    if len(identifiers) == 1:
        return outcomes[0]
    return {
        "run_ids": [str(identifier) for identifier in identifiers],
        "status": outcomes[-1]["status"],
        "success": all(row["success"] for row in outcomes),
        "outcomes": outcomes,
    }


@app.task(base=CVDTask, bind=True)
def execute_cvd_run(
    self, run_id: str, org_id: Optional[str] = None, following: Optional[list[str]] = None
):
    """Simulate one approved CVD recipe per run in the authenticated organization's batch."""
    if not org_id:
        # Old messages carried only a run ID. Do not re-enable admin tenancy
        # to infer an owner or silently run a record awaiting reconciliation.
        logger.error("Skipped unscoped legacy CVD delivery for %s. Review the run record.", run_id)
        return _status(run_id, "missing_organization", skipped=True)
    ids = [UUID(value) for value in (run_id, *(following or []))]
    return asyncio.run(_execute_batch(ids, UUID(org_id), self.request.id))


# Obsolete task names can still exist in broker history. Accept those messages
# without fabricating predictions, mutating recipes or scheduling further work.
# No environment switch can enable the incompatible legacy chain.
@app.task(base=CVDTask, bind=True)
def predict_virtual_metrology(self, run_id: str):
    return {"status": "disabled", "run_id": str(run_id)}


@app.task(base=CVDTask, bind=True)
def update_spc_charts(self, run_id: str):
    return {"status": "disabled", "run_id": str(run_id)}


@app.task(base=CVDTask, bind=True)
def calculate_r2r_control(self, run_id: str):
    return {"status": "disabled", "run_id": str(run_id)}


@app.task(base=CVDTask, bind=True)
def apply_r2r_control_action(self, recipe_id: UUID):
    return {"status": "disabled", "recipe_id": str(recipe_id)}


# ============================================================================
# Data Export Tasks
# ============================================================================


@app.task(base=CVDTask, bind=True)
def export_run_data(self, run_id: str, export_format: str = "pdf"):
    """Export run data to file (PDF or CSV) — delegates to the sync engine.

    Phase 6.4: the original body was orphaned (no route invoked it) and read
    attribute names that no longer exist on the models (CVDTelemetry.run_id/
    .timestamp/.temperatures, CVDRun.started_at) — it would have crashed on
    first use. app/export/run_export.py queries the real columns and also
    powers GET /api/v1/cvd/runs/{run_id}/export; this task remains for
    callers that want the export done off-request.
    """
    from ..export.run_export import export_cvd_run

    db = SessionLocal()
    try:
        path, media_type, filename = export_cvd_run(db, UUID(run_id), export_format)
        uri = _maybe_upload_export(str(path), f"cvd-exports/{run_id}/{filename}", media_type)
        return {
            "status": "success",
            "run_id": run_id,
            "format": export_format.lower(),
            "file_path": str(path),
            "uri": uri or f"file://{path}",
        }
    except (LookupError, ValueError) as exc:
        return {"status": "error", "message": str(exc)}
    finally:
        db.close()


# NOTE (Phase 1.1): three "pending_implementation" stub tasks and a FULL
# `app.conf.beat_schedule = {...}` reassignment used to live here. On the
# rogue local Celery app they were merely dead; bound to the SHARED app the
# reassignment would have CLOBBERED the real beat schedule defined in
# celery_app.py (monitor-running-cvd-runs, cleanup-old-tasks, the nightly
# retention sweep). The stubs were scheduled-but-unimplemented fabrication —
# removed rather than kept as false capability. Real telemetry retention
# already exists in app/tasks/retention.py (nightly sweep); SPC-limit
# recalculation and VM retraining are tracked as product work in
# docs/PRODUCTION_COMPLETION_PROMPT.md Phase 6.


# ============================================================================
# Task Utilities
# ============================================================================


def get_task_status(task_id: str) -> Dict[str, Any]:
    """Get status of a Celery task"""
    result = app.AsyncResult(task_id)

    return {
        "task_id": task_id,
        "state": result.state,
        "info": result.info,
        "ready": result.ready(),
        "successful": result.successful() if result.ready() else None,
    }


def cancel_task(task_id: str) -> bool:
    """Cancel a running task"""
    result = app.AsyncResult(task_id)
    result.revoke(terminate=True)
    logger.info(f"Task {task_id} cancelled")
    return True

"""
CVD Platform - Celery Tasks
Async task queue for CVD operations
"""

from datetime import datetime
from typing import Any, Dict, Optional
from uuid import UUID
import logging
import asyncio

from celery import Celery, Task, chain
from celery.schedules import crontab
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import selectinload, sessionmaker

from ..models.cvd import (
    CVDRun,
    CVDRecipe,
    CVDResult,
    CVDTelemetry,
    CVDSPCPoint,
    CVDSPCSeries,
    CVDControlAction,
    EnergyMode,
)
from ..schemas.cvd import RunStatus
from ..tools.base import CVDToolManager
from ..simulators.lpcvd_thermal import LPCVDThermalSimulator
from ..simulators.pecvd_plasma import PECVDPlasmaSimulator
from ..ml.vm.model_registry import VMModelRegistry
from ..ml.vm.feature_store import FeatureExtractor
from ..export.pdf_generator import CVDRunReportGenerator
import numpy as np
import pandas as pd
import json
import os
import sys
from pathlib import Path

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

# Initialize VM model registry
vm_registry = VMModelRegistry()

# SHARED Celery app — the same instance the worker runs (`celery -A app.tasks`).
# This module historically created a SECOND Celery("cvd_platform") with a
# HARDCODED redis://localhost:6379 broker: every @app.task below registered on
# that rogue app, so routers/cvd.py's execute_cvd_run.delay() published to a
# broker no worker consumed — CVD runs 500'd or sat QUEUED forever. Binding to
# the shared app (env-driven broker, queue routing in celery_app.py) restores
# the whole CVD execution pipeline. (Phase 1.1 of the production plan.)
from .celery_app import app  # noqa: E402


# Async DB engine for these tasks — env-driven, pointing at the SAME database
# as the rest of the platform. This too was hardcoded (to a nonexistent
# postgresql+asyncpg://user:password@localhost:5432/cvd_platform). The sync
# DATABASE_URL's driver is swapped for asyncpg; create_async_engine does not
# connect until first use, so import stays cheap and CI-safe.
def _async_database_url() -> str:
    url = os.getenv("DATABASE_URL", "postgresql+psycopg://spectra:spectra@localhost:5435/spectra")
    if "+asyncpg" in url:
        return url
    if "+psycopg" in url:
        return url.replace("+psycopg", "+asyncpg")
    return url.replace("postgresql://", "postgresql+asyncpg://")


_async_sessionmaker = None
async_engine = None


def AsyncSessionLocal() -> AsyncSession:
    """Lazily-built async session factory (call-compatible with the old
    module-level sessionmaker: ``async with AsyncSessionLocal() as db``).

    Laziness matters: unit tests import this module with DATABASE_URL set to
    sqlite (no async driver), and CI imports it with no database at all —
    building the engine at import time would crash both. The engine is only
    constructed inside a worker actually executing a task.
    """
    global _async_sessionmaker, async_engine
    if _async_sessionmaker is None:
        async_engine = create_async_engine(_async_database_url(), echo=False, future=True)

        # Worker = server-controlled, cross-org execution context: opt out of
        # RLS via the admin GUC at CONNECT time (survives per-task commits).
        from sqlalchemy import event as _sa_event

        @_sa_event.listens_for(async_engine.sync_engine, "connect")
        def _set_admin_tenancy(dbapi_conn, _record):
            cursor = dbapi_conn.cursor()
            cursor.execute("SET spectra.current_org_id = 'admin'")
            cursor.close()

        _async_sessionmaker = sessionmaker(
            async_engine, class_=AsyncSession, expire_on_commit=False
        )
    return _async_sessionmaker()


# Global tool manager
tool_manager = CVDToolManager()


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
        logger.info(f"Task {self.name} [{task_id}] completed successfully")

    def on_retry(self, exc, task_id, args, kwargs, einfo):
        """Handler for task retry"""
        logger.warning(f"Task {self.name} [{task_id}] retrying: {exc}")


# ============================================================================
# Run Execution Tasks
# ============================================================================


@app.task(base=CVDTask, bind=True, max_retries=3)
def execute_cvd_run(self, run_id: str):
    """
    Execute a CVD run on simulator or hardware.
    This is the main task for running a process.

    Args:
        run_id: UUID of the run to execute
    """
    logger.info(f"Starting CVD run execution: {run_id}")

    # Use asyncio to run async function
    loop = asyncio.get_event_loop()
    result = loop.run_until_complete(_execute_cvd_run_async(UUID(run_id)))

    return result


async def _execute_cvd_run_async(run_id: UUID) -> Dict[str, Any]:
    """Async implementation of run execution"""
    async with AsyncSessionLocal() as db:
        try:
            # Get run details
            query = select(CVDRun).where(CVDRun.id == run_id)
            result = await db.execute(query)
            run = result.scalar_one_or_none()

            if not run:
                raise ValueError(f"Run {run_id} not found")

            # Get recipe. (Phase 1.1: this body was written against a long-
            # gone model API — recipe_id/tool_id/wafer_ids attrs, INITIALIZING/
            # COMPLETED/ERROR enum members, run_id/timestamp telemetry columns.
            # None of it had ever executed because the rogue Celery app meant
            # no worker ran these tasks; every stale name below is now mapped
            # to the real ORM.)
            # Eager-load process_mode: this runs on an AsyncSession, where a
            # later `recipe.process_mode` attribute access would trigger a
            # lazy SELECT outside the async greenlet and raise MissingGreenlet.
            recipe_query = (
                select(CVDRecipe)
                .where(CVDRecipe.id == run.cvd_recipe_id)
                .options(selectinload(CVDRecipe.process_mode))
            )
            recipe_result = await db.execute(recipe_query)
            recipe = recipe_result.scalar_one_or_none()

            if not recipe:
                raise ValueError(f"Recipe {run.cvd_recipe_id} not found")

            # Update run status
            run.status = RunStatus.RUNNING
            run.start_time = datetime.utcnow()
            await db.commit()

            # Resolve process mode + deposited film up front so both the
            # simulator construction AND the result row (film_material is NOT
            # NULL) can rely on them, whether or not the tool is cached.
            # The deposited film is named by CVDRecipe.film_target
            # (film_material is a legacy/optional alias); fall back to an
            # energy-mode default only when neither is set. EnergyMode values
            # are lowercase — compare against the enum member, not an
            # uppercased string (that mismatch aborted every thermal/plasma run).
            process_mode = recipe.process_mode
            energy_mode = process_mode.energy_mode
            film_material = (
                recipe.film_target
                or recipe.film_material
                or {EnergyMode.THERMAL: "Si", EnergyMode.PLASMA: "SiO2"}.get(energy_mode)
            )
            if not film_material:
                raise ValueError(
                    f"Recipe {recipe.id} has no film_target/film_material and no "
                    f"default for energy_mode={energy_mode}; aborting run."
                )

            # Get or create tool simulator
            tool = tool_manager.get_tool(run.instrument_id)

            if not tool:

                if energy_mode == EnergyMode.THERMAL:
                    tool = LPCVDThermalSimulator(
                        tool_id=run.instrument_id,
                        tool_name=f"LPCVD-Sim-{run.instrument_id}",
                        material=film_material,
                    )
                elif energy_mode == EnergyMode.PLASMA:
                    tool = PECVDPlasmaSimulator(
                        tool_id=run.instrument_id,
                        tool_name=f"PECVD-Sim-{run.instrument_id}",
                        material=film_material,
                    )
                else:
                    raise ValueError(f"Unsupported energy mode: {energy_mode}")

                tool_manager.register_tool(tool)
                await tool.initialize_hardware()

            # Bring the tool online. initialize_hardware() sets up the sim's
            # physical variables but leaves _state at OFFLINE; execute_recipe
            # requires IDLE/STABILIZING (OFFLINE -> "Cannot execute recipe in
            # state OFFLINE"). The state machine allows OFFLINE -> IDLE directly.
            from ..tools.base import ToolState  # local import: avoid cycle

            if tool.state not in (ToolState.IDLE, ToolState.STABILIZING):
                await tool.set_state(ToolState.IDLE)

            # Reset film thickness for new run
            if hasattr(tool, "reset_film_thickness"):
                tool.reset_film_thickness()

            # Prepare recipe dict
            recipe_dict = {
                "id": str(recipe.id),
                "name": recipe.name,
                "temperature_profile": recipe.temperature_profile,
                "gas_flows": recipe.gas_flows,
                # The simulators validate pressure in Pa and read
                # pressure_profile["process_pressure_pa"]; that lives in the
                # pressure_setpoints column (pressure_profile_torr is a
                # separate, often-empty Torr view). Prefer setpoints, fall back
                # to an empty dict so validate_recipe reports a clean error
                # instead of AttributeError on None.
                "pressure_profile": recipe.pressure_setpoints or {},
                "plasma_settings": recipe.plasma_settings,
                "recipe_steps": recipe.recipe_steps,
            }

            # Telemetry callback
            telemetry_buffer = []

            async def telemetry_callback(telemetry_point):
                """Persist a simulator TelemetryPoint onto the real columns."""
                pressures = telemetry_point.pressures or {}
                chamber_pa = pressures.get("chamber") or next(iter(pressures.values()), None)
                telemetry_data = CVDTelemetry(
                    cvd_run_id=run_id,
                    org_id=run.org_id,
                    ts=telemetry_point.timestamp,
                    temperature_zones_c=telemetry_point.temperatures,
                    # simulator reports Pa; the column is Torr.
                    chamber_pressure_torr=(chamber_pa / 133.322 if chamber_pa else None),
                    gas_flows_sccm=telemetry_point.gas_flows,
                    rf_power_w=(telemetry_point.plasma_parameters or {}).get("rf_power_w"),
                    other_signals={
                        k: v
                        for k, v in {
                            "pressures_pa": pressures,
                            "plasma_parameters": telemetry_point.plasma_parameters,
                            "rotation_speed_rpm": telemetry_point.rotation_speed_rpm,
                        }.items()
                        if v
                    },
                )

                telemetry_buffer.append(telemetry_data)

                # Bulk insert every 10 points
                if len(telemetry_buffer) >= 10:
                    db.add_all(telemetry_buffer)
                    await db.commit()
                    telemetry_buffer.clear()

            # Execute recipe
            logger.info(f"Executing recipe {recipe.name} for run {run_id}")
            success = await tool.execute_recipe(recipe_dict, run_id, telemetry_callback)

            # Flush remaining telemetry
            if telemetry_buffer:
                db.add_all(telemetry_buffer)
                await db.commit()

            # Update run status
            if success:
                run.status = RunStatus.SUCCEEDED
                run.end_time = datetime.utcnow()
                run.duration_seconds = (run.end_time - run.start_time).total_seconds()

                # Final film metrics from the simulator -> one result row per
                # run (CVDResult has no per-wafer column; wafer breakdown, when
                # it exists, arrives via metrology ingestion).
                final_thickness = None
                if hasattr(tool, "get_film_thickness"):
                    final_thickness = tool.get_film_thickness()
                    final_uniformity = tool.get_uniformity()
                    db.add(
                        CVDResult(
                            cvd_run_id=run_id,
                            org_id=run.org_id,
                            # film_material is NOT NULL on cvd_results; use the
                            # resolved deposition material (film_target is the
                            # populated recipe column, film_material a fallback).
                            film_material=film_material,
                            thickness_mean_nm=final_thickness,
                            thickness_uniformity_pct=final_uniformity,
                        )
                    )

                logger.info(
                    "Run %s completed successfully.%s",
                    run_id,
                    f" Thickness: {final_thickness:.2f} nm" if final_thickness else "",
                )

            else:
                run.status = RunStatus.FAILED
                run.end_time = datetime.utcnow()
                logger.error(f"Run {run_id} failed")

            await db.commit()

            # Phase 6.2: feed the notifications dropdown. Fire-and-forget on
            # its own session — must never affect the committed run above.
            from services.shared.notify import notify_org

            notify_org(
                run.org_id,
                type="run_completed" if success else "run_failed",
                severity="success" if success else "warning",
                title=f"CVD run {run.run_number} {'completed' if success else 'failed'}",
                message=(
                    f"Duration {run.duration_seconds:.0f}s"
                    if success and run.duration_seconds
                    else None
                ),
                entity_type="cvd_run",
                entity_id=str(run_id),
            )

            # Post-processing chain (VM prediction -> SPC -> R2R control).
            #
            # These three tasks were authored against an OLDER CVD ORM and were
            # NEVER executed (the rogue Celery app in this module meant no worker
            # ever consumed them). They reference columns/shapes that no longer
            # exist — CVDTelemetry.temperatures (now temperature_zones_c),
            # CVDResult.vm_predicted_thickness_nm (now the vm_predictions JSONB),
            # CVDRecipe.process_time_s (now derived from recipe_steps) — so
            # firing them would spawn three guaranteed-failing tasks after every
            # otherwise-successful run.
            #
            # Reconciling VM/SPC/R2R against the real schema is its own unit of
            # work (tracked as a follow-up); until then we do NOT auto-fire code
            # paths we can't stand behind. Run EXECUTION — the Phase 1.1 goal —
            # is complete and independent of this chain: the run is already
            # committed SUCCEEDED above, with real telemetry + a result row.
            # Enable the chain explicitly once reconciled: CVD_ENABLE_POSTPROC=1.
            if success and os.getenv("CVD_ENABLE_POSTPROC", "0") == "1":
                chain(
                    predict_virtual_metrology.s(str(run_id)),
                    update_spc_charts.s(str(run_id)),
                    calculate_r2r_control.s(str(run_id)),
                ).apply_async()

            return {
                "run_id": str(run_id),
                "status": run.status.value,
                "duration_s": run.duration_seconds,
                "success": success,
            }

        except Exception as e:
            logger.exception(f"Error executing run {run_id}: {e}")

            # Update run to error state
            if run:
                run.status = RunStatus.FAILED
                run.end_time = datetime.utcnow()
                await db.commit()

            raise


# ============================================================================
# Virtual Metrology Tasks
# ============================================================================


@app.task(base=CVDTask, bind=True)
def predict_virtual_metrology(self, run_id: str):
    """
    Predict film properties using virtual metrology models.

    Args:
        run_id: UUID of the run
    """
    logger.info(f"Running virtual metrology prediction for run {run_id}")

    loop = asyncio.get_event_loop()
    result = loop.run_until_complete(_predict_vm_async(UUID(run_id)))

    return result


async def _predict_vm_async(run_id: UUID) -> Dict[str, Any]:
    """Async VM prediction"""
    async with AsyncSessionLocal() as db:
        try:
            # Get telemetry data
            query = (
                select(CVDTelemetry)
                .where(CVDTelemetry.run_id == run_id)
                .order_by(CVDTelemetry.timestamp)
            )
            result = await db.execute(query)
            telemetry_points = result.scalars().all()

            if not telemetry_points:
                logger.warning(f"No telemetry data for run {run_id}")
                return {"status": "no_data"}

            # Extract features using feature engineering
            feature_extractor = FeatureExtractor()

            # Extract statistical features from telemetry
            features_dict = feature_extractor.extract_from_telemetry(telemetry_points)

            # Convert to numpy array for ML model
            feature_names = list(features_dict.keys())
            features = np.array([features_dict[name] for name in feature_names]).reshape(1, -1)

            # Load and use actual ML model for prediction
            try:
                # Try to get the production model for this run's process mode
                production_models = vm_registry.list_production_models()

                if production_models:
                    # Use the first production model (in practice, filter by process_mode_id)
                    model_id = production_models[0]
                    predictions, confidence = vm_registry.predict(
                        model_id=model_id, features=features, feature_names=feature_names
                    )
                    predicted_thickness = float(predictions[0])
                    model_confidence = float(confidence[0])

                    logger.info(
                        f"VM prediction using model {model_id}: {predicted_thickness:.2f} nm (confidence: {model_confidence:.3f})"
                    )
                else:
                    # Fallback to simple model if no trained model available
                    logger.warning("No production VM models available, using fallback linear model")
                    avg_temp = features_dict.get("avg_temperature", 650.0)
                    avg_pressure = features_dict.get("avg_pressure", 100.0)
                    predicted_thickness = (
                        avg_temp * 0.15 + avg_pressure * 0.05
                    )  # Simple linear fallback
                    model_confidence = 0.5  # Low confidence for fallback

            except Exception as e:
                logger.error(f"Error in VM prediction: {e}, using fallback")
                avg_temp = sum(
                    sum(t.temperatures.values()) / len(t.temperatures) for t in telemetry_points
                ) / len(telemetry_points)
                predicted_thickness = avg_temp * 0.15
                model_confidence = 0.3  # Very low confidence for error fallback

            # Update results with VM prediction
            results_query = select(CVDResult).where(CVDResult.run_id == run_id)
            results_result = await db.execute(results_query)
            results = results_result.scalars().all()

            for result_obj in results:
                result_obj.vm_predicted_thickness_nm = predicted_thickness
                result_obj.vm_confidence = model_confidence

            await db.commit()

            logger.info(
                f"VM prediction complete for run {run_id}: {predicted_thickness:.2f} nm (confidence: {model_confidence:.3f})"
            )

            return {
                "run_id": str(run_id),
                "predicted_thickness_nm": predicted_thickness,
                "confidence": model_confidence,
            }

        except Exception as e:
            logger.exception(f"Error in VM prediction for run {run_id}: {e}")
            raise


# ============================================================================
# SPC Tasks
# ============================================================================


@app.task(base=CVDTask, bind=True)
def update_spc_charts(self, run_id: str):
    """
    Update SPC control charts with new run data.

    Args:
        run_id: UUID of the run
    """
    logger.info(f"Updating SPC charts for run {run_id}")

    loop = asyncio.get_event_loop()
    result = loop.run_until_complete(_update_spc_async(UUID(run_id)))

    return result


async def _update_spc_async(run_id: UUID) -> Dict[str, Any]:
    """Async SPC update"""
    async with AsyncSessionLocal() as db:
        try:
            # Get results
            results_query = select(CVDResult).where(CVDResult.run_id == run_id)
            results_result = await db.execute(results_query)
            results = results_result.scalars().all()

            if not results:
                logger.warning(f"No results for run {run_id}")
                return {"status": "no_results"}

            # Get run details
            run_query = select(CVDRun).where(CVDRun.id == run_id)
            run_result = await db.execute(run_query)
            run = run_result.scalar_one_or_none()

            if not run:
                return {"status": "run_not_found"}

            # Find active SPC series for this recipe
            spc_query = select(CVDSPCSeries).where(
                CVDSPCSeries.recipe_id == run.recipe_id,
                CVDSPCSeries.is_active == True,
            )
            spc_result = await db.execute(spc_query)
            spc_series_list = spc_result.scalars().all()

            points_added = 0

            for series in spc_series_list:
                metric = series.metric_name

                # Get metric value from results
                for result_obj in results:
                    value = None

                    if metric == "thickness":
                        value = result_obj.thickness_nm
                    elif metric == "uniformity":
                        value = result_obj.uniformity_pct
                    elif metric == "stress":
                        value = result_obj.stress_mpa

                    if value is None:
                        continue

                    # Check for violations (simplified)
                    out_of_control = False
                    violation_rules = []

                    if value > series.ucl:
                        out_of_control = True
                        violation_rules.append("above_ucl")
                    elif value < series.lcl:
                        out_of_control = True
                        violation_rules.append("below_lcl")

                    if series.usl and value > series.usl:
                        out_of_control = True
                        violation_rules.append("above_usl")
                    elif series.lsl and value < series.lsl:
                        out_of_control = True
                        violation_rules.append("below_lsl")

                    # Create SPC point
                    spc_point = CVDSPCPoint(
                        series_id=series.id,
                        run_id=run_id,
                        timestamp=result_obj.measurement_timestamp,
                        value=value,
                        out_of_control=out_of_control,
                        violation_rules=violation_rules,
                    )

                    db.add(spc_point)
                    points_added += 1

                    if out_of_control:
                        logger.warning(
                            f"SPC violation for run {run_id}, series {series.id}: "
                            f"{metric}={value:.2f}, violations={violation_rules}"
                        )

            await db.commit()

            logger.info(f"SPC update complete for run {run_id}: {points_added} points added")

            return {
                "run_id": str(run_id),
                "points_added": points_added,
            }

        except Exception as e:
            logger.exception(f"Error updating SPC for run {run_id}: {e}")
            raise


# ============================================================================
# R2R Control Tasks
# ============================================================================


@app.task(base=CVDTask, bind=True)
def calculate_r2r_control(self, run_id: str):
    """
    Calculate Run-to-Run control adjustments.

    Args:
        run_id: UUID of the run
    """
    logger.info(f"Calculating R2R control for run {run_id}")

    loop = asyncio.get_event_loop()
    result = loop.run_until_complete(_calculate_r2r_async(UUID(run_id)))

    return result


async def _calculate_r2r_async(run_id: UUID) -> Dict[str, Any]:
    """Async R2R calculation"""
    async with AsyncSessionLocal() as db:
        try:
            # Get run and results
            run_query = select(CVDRun).where(CVDRun.id == run_id)
            run_result = await db.execute(run_query)
            run = run_result.scalar_one_or_none()

            if not run:
                return {"status": "run_not_found"}

            results_query = select(CVDResult).where(CVDResult.run_id == run_id)
            results_result = await db.execute(results_query)
            results = results_result.scalars().all()

            if not results:
                return {"status": "no_results"}

            # Get recipe and target
            recipe_query = select(CVDRecipe).where(CVDRecipe.id == run.recipe_id)
            recipe_result = await db.execute(recipe_query)
            recipe = recipe_result.scalar_one_or_none()

            if not recipe or not recipe.target_thickness_nm:
                return {"status": "no_target"}

            target_thickness = recipe.target_thickness_nm

            # Calculate average measured thickness
            measured_thickness = sum(r.thickness_nm for r in results if r.thickness_nm) / len(
                results
            )

            # Calculate error
            error = target_thickness - measured_thickness
            error_pct = (error / target_thickness) * 100

            # Simple EWMA control
            lambda_ewma = 0.3  # Smoothing factor
            gain = 0.8  # Control gain

            # Calculate adjustment
            time_adjustment_s = gain * (error / target_thickness) * recipe.process_time_s

            # Constrain adjustment (max ±10%)
            max_adjustment = recipe.process_time_s * 0.10
            time_adjustment_s = max(-max_adjustment, min(max_adjustment, time_adjustment_s))

            new_process_time = recipe.process_time_s + time_adjustment_s

            logger.info(
                f"R2R control for run {run_id}: "
                f"Error={error:.2f} nm ({error_pct:.1f}%), "
                f"Adjustment={time_adjustment_s:.1f}s, "
                f"New time={new_process_time:.1f}s"
            )

            # Create control action record
            control_action = CVDControlAction(
                org_id=run.org_id,
                run_id=run_id,
                cvd_recipe_id=run.recipe_id,
                controller_type="R2R_EWMA",
                action_type="adjust_time",
                target_value=target_thickness,
                measured_value=measured_thickness,
                error=error,
                adjustment={
                    "parameter": "process_time_s",
                    "old_value": recipe.process_time_s,
                    "new_value": new_process_time,
                    "delta": time_adjustment_s,
                    "error_nm": error,
                    "error_pct": error_pct,
                    "gain": gain,
                    "lambda_ewma": lambda_ewma,
                },
                applied=False,  # Will be applied to next run automatically
                timestamp=datetime.utcnow(),
            )

            db.add(control_action)
            await db.commit()
            await db.refresh(control_action)

            logger.info(
                f"Created R2R control action {control_action.id} for run {run_id}: "
                f"adjust process_time from {recipe.process_time_s}s to {new_process_time}s"
            )

            return {
                "run_id": str(run_id),
                "control_action_id": str(control_action.id),
                "target_thickness_nm": target_thickness,
                "measured_thickness_nm": measured_thickness,
                "error_nm": error,
                "error_pct": error_pct,
                "time_adjustment_s": time_adjustment_s,
                "new_process_time_s": new_process_time,
                "applied": False,
            }

        except Exception as e:
            logger.exception(f"Error in R2R control for run {run_id}: {e}")
            raise


@app.task(base=CVDTask, bind=True)
async def apply_r2r_control_action(self, recipe_id: UUID) -> Dict[str, Any]:
    """
    Apply the latest unapplied R2R control action to a recipe.
    Called automatically before starting a new run.

    Args:
        recipe_id: UUID of the recipe

    Returns:
        Dict with action details or status
    """
    async with AsyncSessionLocal() as db:
        try:
            # Get the latest unapplied control action for this recipe
            query = (
                select(CVDControlAction)
                .where(
                    CVDControlAction.cvd_recipe_id == recipe_id, CVDControlAction.applied == False
                )
                .order_by(CVDControlAction.created_at.desc())
                .limit(1)
            )
            result = await db.execute(query)
            control_action = result.scalar_one_or_none()

            if not control_action:
                logger.info(f"No pending R2R control actions for recipe {recipe_id}")
                return {"status": "no_action", "recipe_id": str(recipe_id)}

            # Get the recipe
            recipe_query = select(CVDRecipe).where(CVDRecipe.id == recipe_id)
            recipe_result = await db.execute(recipe_query)
            recipe = recipe_result.scalar_one_or_none()

            if not recipe:
                logger.error(f"Recipe {recipe_id} not found")
                return {"status": "recipe_not_found"}

            # Apply the adjustment
            adjustment = control_action.adjustment
            parameter = adjustment.get("parameter")
            new_value = adjustment.get("new_value")

            if parameter == "process_time_s":
                old_value = recipe.process_time_s
                recipe.process_time_s = new_value
            elif parameter == "temperature_c":
                old_value = recipe.temperature_c
                recipe.temperature_c = new_value
            elif parameter == "pressure_torr":
                old_value = recipe.pressure_torr
                recipe.pressure_torr = new_value
            else:
                logger.warning(f"Unknown R2R parameter: {parameter}")
                return {"status": "unknown_parameter", "parameter": parameter}

            # Mark action as applied
            control_action.applied = True
            control_action.applied_at = datetime.utcnow()

            await db.commit()

            logger.info(
                f"Applied R2R control action {control_action.id}: "
                f"{parameter} changed from {old_value} to {new_value}"
            )

            return {
                "status": "applied",
                "recipe_id": str(recipe_id),
                "control_action_id": str(control_action.id),
                "parameter": parameter,
                "old_value": old_value,
                "new_value": new_value,
            }

        except Exception as e:
            logger.exception(f"Error applying R2R control action for recipe {recipe_id}: {e}")
            raise


# ============================================================================
# Data Export Tasks
# ============================================================================


@app.task(base=CVDTask, bind=True)
def export_run_data(self, run_id: str, export_format: str = "pdf"):
    """
    Export run data to file (PDF or CSV).

    Args:
        run_id: UUID of the run
        export_format: Export format ('pdf', 'csv', 'json')

    Returns:
        Dict with export status and file path
    """
    logger.info(f"Exporting run {run_id} to {export_format}")

    try:
        # Import here to avoid circular dependencies
        from sqlalchemy.orm import Session
        from services.shared.db.base import SessionLocal

        db: Session = SessionLocal()

        try:
            # Query run data
            run = db.query(CVDRun).filter(CVDRun.id == UUID(run_id)).first()
            if not run:
                return {"status": "error", "message": "Run not found"}

            # Query recipe
            recipe = (
                db.query(CVDRecipe).filter(CVDRecipe.id == run.recipe_id).first()
                if run.recipe_id
                else None
            )

            # Query telemetry
            telemetry_points = (
                db.query(CVDTelemetry)
                .filter(CVDTelemetry.run_id == UUID(run_id))
                .order_by(CVDTelemetry.timestamp.asc())
                .all()
            )

            # Query results
            results = db.query(CVDResult).filter(CVDResult.cvd_run_id == UUID(run_id)).all()

            # Query SPC data
            spc_points = db.query(CVDSPCPoint).filter(CVDSPCPoint.cvd_run_id == UUID(run_id)).all()

            if export_format.lower() == "pdf":
                # Generate PDF report
                pdf_generator = CVDRunReportGenerator(output_dir="/tmp/reports")

                # Prepare data structures
                run_data = {
                    "id": str(run.id),
                    "recipe_id": str(run.recipe_id) if run.recipe_id else None,
                    "org_id": str(run.org_id),
                    "process_mode": run.process_mode if hasattr(run, "process_mode") else "LPCVD",
                    "status": run.status.value if hasattr(run.status, "value") else str(run.status),
                    "started_at": run.started_at.isoformat() if run.started_at else None,
                    "finished_at": run.finished_at.isoformat() if run.finished_at else None,
                    "recipe": {
                        "temperature_c": recipe.temperature_c if recipe else None,
                        "pressure_torr": recipe.pressure_torr if recipe else None,
                        "process_time_s": recipe.process_time_s if recipe else None,
                        "rf_power_w": recipe.rf_power_w if recipe else None,
                        "gas_flows_sccm": recipe.gas_flows if recipe else {},
                    },
                }

                telemetry_data = [
                    {
                        "timestamp": t.timestamp.isoformat() if t.timestamp else None,
                        "temperatures": t.temperatures or {},
                        "pressures": t.pressures or {},
                        "gas_flows": t.gas_flows or {},
                    }
                    for t in telemetry_points
                ]

                results_data = None
                if results:
                    result = results[0]  # Take first result
                    results_data = {
                        "thickness_mean_nm": result.thickness_mean_nm,
                        "thickness_target_nm": getattr(recipe, "target_thickness_nm", None),
                        "thickness_tolerance_nm": 10.0,  # Default tolerance
                        "uniformity_pct": result.uniformity_pct,
                        "uniformity_spec_pct": 5.0,
                        "stress_mpa": result.stress_mpa,
                        "adhesion_score": result.adhesion_score,
                    }

                spc_data = [
                    {
                        "value": pt.value,
                        "timestamp": pt.ts.isoformat() if pt.ts else None,
                        "violation": pt.violation,
                    }
                    for pt in spc_points
                ]

                # Generate PDF
                pdf_path = pdf_generator.generate_report(
                    run_data=run_data,
                    telemetry_data=telemetry_data,
                    results_data=results_data,
                    spc_data=spc_data,
                )

                logger.info(f"PDF report generated: {pdf_path}")

                return {
                    "status": "success",
                    "run_id": run_id,
                    "format": "pdf",
                    "file_path": str(pdf_path),
                    "message": f"PDF report generated successfully",
                }

            elif export_format.lower() == "csv":
                # Export telemetry to CSV
                if not telemetry_points:
                    return {"status": "error", "message": "No telemetry data to export"}

                # Convert to DataFrame
                data_records = []
                for t in telemetry_points:
                    record = {
                        "timestamp": t.timestamp,
                        "run_id": str(run_id),
                    }
                    # Flatten temperatures
                    if t.temperatures:
                        for zone, temp in t.temperatures.items():
                            record[f"temperature_{zone}"] = temp
                    # Flatten pressures
                    if t.pressures:
                        for zone, pressure in t.pressures.items():
                            record[f"pressure_{zone}"] = pressure
                    # Flatten gas flows
                    if t.gas_flows:
                        for gas, flow in t.gas_flows.items():
                            record[f"flow_{gas}"] = flow

                    data_records.append(record)

                df = pd.DataFrame(data_records)

                # Save to CSV (local first; mirrored to object storage below).
                csv_path = f"/tmp/reports/cvd_run_{run_id}_telemetry.csv"
                os.makedirs(os.path.dirname(csv_path), exist_ok=True)
                df.to_csv(csv_path, index=False)

                logger.info(f"CSV export completed: {csv_path}")

                s3_key = f"exports/cvd/{run_id}/telemetry.csv"
                presigned = _maybe_upload_export(csv_path, s3_key, "text/csv")

                return {
                    "status": "success",
                    "run_id": run_id,
                    "format": "csv",
                    "file_path": csv_path,
                    "s3_key": s3_key if presigned else None,
                    "presigned_url": presigned,
                    "num_records": len(df),
                    "message": f"CSV export completed with {len(df)} records",
                }

            elif export_format.lower() == "json":
                # Export to JSON
                export_data = {
                    "run": {
                        "id": str(run.id),
                        "status": (
                            run.status.value if hasattr(run.status, "value") else str(run.status)
                        ),
                        "started_at": run.started_at.isoformat() if run.started_at else None,
                        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
                    },
                    "recipe": (
                        {
                            "temperature_c": recipe.temperature_c if recipe else None,
                            "pressure_torr": recipe.pressure_torr if recipe else None,
                            "process_time_s": recipe.process_time_s if recipe else None,
                        }
                        if recipe
                        else None
                    ),
                    "telemetry": [
                        {
                            "timestamp": t.timestamp.isoformat() if t.timestamp else None,
                            "temperatures": t.temperatures,
                            "pressures": t.pressures,
                            "gas_flows": t.gas_flows,
                        }
                        for t in telemetry_points
                    ],
                    "results": [
                        {
                            "thickness_mean_nm": r.thickness_mean_nm,
                            "uniformity_pct": r.uniformity_pct,
                            "stress_mpa": r.stress_mpa,
                        }
                        for r in results
                    ],
                }

                json_path = f"/tmp/reports/cvd_run_{run_id}_export.json"
                os.makedirs(os.path.dirname(json_path), exist_ok=True)
                with open(json_path, "w") as f:
                    json.dump(export_data, f, indent=2)

                logger.info(f"JSON export completed: {json_path}")

                s3_key = f"exports/cvd/{run_id}/export.json"
                presigned = _maybe_upload_export(json_path, s3_key, "application/json")

                return {
                    "status": "success",
                    "run_id": run_id,
                    "format": "json",
                    "file_path": json_path,
                    "s3_key": s3_key if presigned else None,
                    "presigned_url": presigned,
                    "message": "JSON export completed",
                }

            else:
                return {"status": "error", "message": f"Unsupported export format: {export_format}"}

        finally:
            db.close()

    except Exception as e:
        logger.exception(f"Error exporting run {run_id}: {e}")
        return {"status": "error", "run_id": run_id, "message": str(e)}


# ============================================================================
# Periodic Tasks
# ============================================================================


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

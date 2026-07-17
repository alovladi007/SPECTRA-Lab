"""
Oxidation Platform - Celery Tasks
Async task queue for oxidation operations.

Session 2.3 implementation: replaced the placeholder
`time.sleep(2)` body of `execute_oxidation_run` with a real Deal-Grove
oxide-growth simulation driven by the recipe's temperature, time, and
ambient (dry / wet) settings, and replaced the placeholder
`process_oxidation_results` with growth-rate computation against the
target thickness. Both physics paths use
services/analysis/app/simulation/oxidation/deal_grove.py.

Constraints from BUILD_PLAN 2.3:
  - Recipe parameters validated (units, ranges) before use; bad
    recipes fail at task start, not produce garbage.
  - All physics is delegated to the existing module — no new physics
    in this task file.
"""

from datetime import datetime
from uuid import UUID
import logging

from celery import Task
from ..tasks.celery_app import app
from ..models.oxidation import OxidationRun, OxidationRecipe, OxidationType
from ..schemas.cvd import RunStatus
from ..simulation.oxidation import deal_grove

logger = logging.getLogger(__name__)


# ============================================================================
# Base Task Class
# ============================================================================


class OxidationTask(Task):
    """Base task with error handling and logging"""

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error(f"Task {self.name} [{task_id}] failed: {exc}")

    def on_success(self, retval, task_id, args, kwargs):
        logger.info(f"Task {self.name} [{task_id}] completed successfully")

    def on_retry(self, exc, task_id, args, kwargs, einfo):
        logger.warning(f"Task {self.name} [{task_id}] retrying: {exc}")


# ============================================================================
# Recipe validation
# ============================================================================


def _validate_oxidation_recipe(recipe: OxidationRecipe) -> None:
    """Validate recipe ranges before running. Raises ValueError on bad input.

    Deal-Grove rate constants are tabulated for 700-1200°C dry/wet
    silicon oxidation. Outside that window the model extrapolates and
    we don't trust the result, so we reject up front.
    """
    if recipe.temperature_c is None or not (700.0 <= recipe.temperature_c <= 1200.0):
        raise ValueError(
            f"OxidationRecipe.temperature_c must be in [700, 1200] °C; "
            f"got {recipe.temperature_c}"
        )
    if recipe.time_minutes is None or not (0.0 < recipe.time_minutes <= 24 * 60):
        raise ValueError(
            f"OxidationRecipe.time_minutes must be in (0, 1440] min; " f"got {recipe.time_minutes}"
        )
    if recipe.oxidation_type not in (OxidationType.DRY, OxidationType.WET):
        raise ValueError(
            f"OxidationRecipe.oxidation_type must be DRY or WET; " f"got {recipe.oxidation_type}"
        )


# ============================================================================
# Run Execution Tasks
# ============================================================================


@app.task(base=OxidationTask, bind=True, max_retries=3)
def execute_oxidation_run(self, run_id: str):
    """
    Execute an oxidation run. The result thickness is computed from the
    recipe's temperature + time + ambient via the Deal-Grove model.
    """
    logger.info(f"Starting oxidation run execution: {run_id}")

    try:
        from sqlalchemy.orm import Session
        from .worker_db import WorkerSessionLocal as SessionLocal

        db: Session = SessionLocal()

        try:
            run = db.query(OxidationRun).filter(OxidationRun.id == UUID(run_id)).first()
            if not run:
                logger.error(f"Run {run_id} not found")
                return {"status": "error", "message": "Run not found"}

            recipe = db.query(OxidationRecipe).filter(OxidationRecipe.id == run.recipe_id).first()
            if not recipe:
                run.status = RunStatus.FAILED
                run.error_message = f"Recipe {run.recipe_id} not found"
                run.completed_at = datetime.utcnow()
                db.commit()
                return {"status": "error", "message": run.error_message}

            # Fail fast on bad recipes — no garbage results.
            _validate_oxidation_recipe(recipe)

            run.status = RunStatus.RUNNING
            run.started_at = datetime.utcnow()
            db.commit()
            logger.info(
                f"oxidation.run.started run_id={run_id} T={recipe.temperature_c}°C "
                f"t={recipe.time_minutes}min ambient={recipe.oxidation_type.value}"
            )

            # Deal-Grove: thickness in μm given T (°C), t (hours), ambient.
            t_hours = recipe.time_minutes / 60.0
            x_ox_um = deal_grove.thickness_at_time(
                t=t_hours,
                T=recipe.temperature_c,
                ambient=recipe.oxidation_type.value,  # 'dry' or 'wet'
                pressure=1.0,
                x_i=0.0,
            )
            x_ox_nm = float(x_ox_um) * 1000.0

            # Persist as-run state. Real hardware paths will override
            # these from the wafer-level metrology in
            # process_oxidation_results; sim runs use the model output
            # directly.
            run.actual_temperature_c = recipe.temperature_c
            run.actual_time_minutes = recipe.time_minutes
            run.actual_thickness_nm = x_ox_nm

            run.status = RunStatus.SUCCEEDED
            run.completed_at = datetime.utcnow()
            db.commit()

            # Phase 6.2: notifications dropdown feed (fire-and-forget).
            from services.shared.notify import notify_org

            notify_org(
                run.org_id,
                type="run_completed",
                severity="success",
                title=f"Oxidation run {run.run_number or run_id} completed",
                message=f"Oxide thickness {x_ox_nm:.1f} nm",
                entity_type="oxidation_run",
                entity_id=str(run_id),
            )

            logger.info(f"oxidation.run.completed run_id={run_id} thickness_nm={x_ox_nm:.2f}")

            return {
                "status": "success",
                "run_id": run_id,
                "started_at": run.started_at.isoformat() if run.started_at else None,
                "completed_at": run.completed_at.isoformat() if run.completed_at else None,
                "actual_thickness_nm": x_ox_nm,
            }

        finally:
            db.close()

    except ValueError as exc:
        # Bad recipe — don't retry. Mark FAILED with the validation message.
        logger.error(f"oxidation.run.invalid_recipe run_id={run_id} err={exc}")
        try:
            db = SessionLocal()
            run = db.query(OxidationRun).filter(OxidationRun.id == UUID(run_id)).first()
            if run:
                run.status = RunStatus.FAILED
                run.error_message = str(exc)
                run.completed_at = datetime.utcnow()
                db.commit()
            db.close()
        except Exception:
            pass
        return {"status": "error", "message": str(exc)}

    except Exception as e:
        logger.exception(f"Error executing oxidation run {run_id}: {e}")
        try:
            db = SessionLocal()
            run = db.query(OxidationRun).filter(OxidationRun.id == UUID(run_id)).first()
            if run:
                run.status = RunStatus.FAILED
                run.completed_at = datetime.utcnow()
                run.error_message = str(e)[:500]
                db.commit()
            db.close()
        except Exception:
            pass
        raise self.retry(exc=e, countdown=60)


@app.task(base=OxidationTask, bind=True)
def process_oxidation_results(self, run_id: str):
    """
    Compute derived results for a completed oxidation run:
    growth-rate over the run's process time, and target-tolerance
    pass/fail flag if the recipe specified a target thickness.

    Note: SPC chart updates and notification dispatch are deferred to
    Phase 5 (observability) where the wiring lands centrally rather
    than per-task.
    """
    logger.info(f"Processing oxidation results for run: {run_id}")

    from sqlalchemy.orm import Session
    from .worker_db import WorkerSessionLocal as SessionLocal

    db: Session = SessionLocal()
    try:
        run = db.query(OxidationRun).filter(OxidationRun.id == UUID(run_id)).first()
        if not run:
            return {"status": "error", "message": "Run not found"}

        recipe = db.query(OxidationRecipe).filter(OxidationRecipe.id == run.recipe_id).first()
        if not recipe:
            return {"status": "error", "message": "Recipe not found"}

        thickness_nm = run.measured_thickness_nm or run.actual_thickness_nm
        if thickness_nm is None:
            return {
                "status": "skipped",
                "message": "Run has no measured/actual thickness; nothing to process",
                "run_id": run_id,
            }

        # Growth rate over the actual run duration.
        time_min = run.actual_time_minutes or recipe.time_minutes
        growth_rate_nm_per_min = thickness_nm / time_min if time_min > 0 else None

        # Target-tolerance check if the recipe specified one.
        within_tolerance = None
        deviation_nm = None
        if recipe.target_thickness_nm is not None:
            deviation_nm = thickness_nm - recipe.target_thickness_nm
            tol = recipe.thickness_tolerance_nm or 0.0
            within_tolerance = abs(deviation_nm) <= tol if tol > 0 else None

        result = {
            "status": "success",
            "run_id": run_id,
            "thickness_nm": thickness_nm,
            "growth_rate_nm_per_min": growth_rate_nm_per_min,
            "target_thickness_nm": recipe.target_thickness_nm,
            "deviation_nm": deviation_nm,
            "within_tolerance": within_tolerance,
        }
        logger.info(f"oxidation.results.processed {result}")
        return result

    finally:
        db.close()

"""
Diffusion Platform - Celery Tasks
Async task queue for diffusion operations.

Session 2.3 implementation: replaced the placeholder `time.sleep(2)`
body of `execute_diffusion_run` with a real Fick's-2nd-law simulation
driven by the recipe's temperature, time, ambient, and dopant settings,
and replaced the placeholder `process_diffusion_results` with
junction-depth and (rough) sheet-resistance computation from the
simulated dopant profile.

All physics is delegated to services/analysis/app/simulation/diffusion/
(Fick1D + erfc helpers). No physics in this task file.

Constraints from BUILD_PLAN 2.3:
  - Recipe parameters validated (units, ranges) before use; bad
    recipes fail at task start, not produce garbage.
"""

from datetime import datetime
from typing import Dict, Optional, Tuple
from uuid import UUID, uuid4
import logging

import numpy as np
from scipy.integrate import trapezoid  # np.trapz removed in numpy 2.0
from celery import Task

from ..tasks.celery_app import app
from ..models.diffusion import (
    DiffusionRecipe,
    DiffusionResult,
    DiffusionRun,
    DopantType,
)
from ..schemas.cvd import RunStatus
from ..simulation.diffusion.fick_fd import quick_solve_constant_D

logger = logging.getLogger(__name__)


# ============================================================================
# Dopant pre-exponentials and activation energies for silicon
# ----------------------------------------------------------------------------
# Tabulated D0 (cm²/s) and Ea (eV) for substitutional self-diffusion in
# Si. These are the same values quick_solve_constant_D's docstring
# example uses (boron) — sourced from standard semiconductor process
# texts (Plummer, Deal, Griffin "Silicon VLSI Technology" Ch. 4).
DOPANT_DIFFUSION_PARAMS: Dict[DopantType, Tuple[float, float]] = {
    DopantType.BORON: (0.76, 3.46),  # B in Si
    DopantType.PHOSPHORUS: (3.85, 3.66),  # P in Si (high-conc regime varies)
    DopantType.ARSENIC: (24.0, 4.08),  # As in Si
    DopantType.ANTIMONY: (12.9, 3.98),  # Sb in Si
}


# ============================================================================
# Base Task Class
# ============================================================================


class DiffusionTask(Task):
    """Base task with error handling and logging"""

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error(f"Task {self.name} [{task_id}] failed: {exc}")

    def on_success(self, retval, task_id, args, kwargs):
        logger.info(f"Task {self.name} [{task_id}] completed successfully")

    def on_retry(self, exc, task_id, args, kwargs, einfo):
        logger.warning(f"Task {self.name} [{task_id}] retrying: {exc}")


# ============================================================================
# Recipe parsing + validation
# ============================================================================


def _extract_temperature_and_time_min(recipe: DiffusionRecipe) -> Tuple[float, float]:
    """Pull peak temperature (°C) and total time-at-temperature (min)
    from the recipe's flexible JSON profile.

    Recognized shapes (in priority order):
      1. {"hold_temp_c": ..., "hold_time_min": ...}
      2. {"peak_temp_c": ..., "soak_time_min": ...}
      3. recipe_steps: [...] with at least one {"step": "soak", ...} entry

    Falls back to the furnace's max_temperature_c if no temp is found.
    """
    profile = recipe.temperature_profile or {}

    temp_c = profile.get("hold_temp_c") or profile.get("peak_temp_c")
    time_min = profile.get("hold_time_min") or profile.get("soak_time_min")

    if temp_c is None or time_min is None:
        # Look in recipe_steps for soak step
        for step in recipe.recipe_steps or []:
            if step.get("step") in ("soak", "hold"):
                temp_c = temp_c or step.get("temp_c") or step.get("temperature_c")
                time_min = time_min or step.get("duration_min") or step.get("time_min")
                break

    if temp_c is None or time_min is None:
        raise ValueError(
            f"DiffusionRecipe {recipe.id} has no usable temperature/time. "
            f"Expected hold_temp_c+hold_time_min in temperature_profile, "
            f"or a 'soak'/'hold' step in recipe_steps."
        )

    return float(temp_c), float(time_min)


def _validate_diffusion_recipe(recipe: DiffusionRecipe) -> Tuple[float, float]:
    """Validate recipe ranges and return (temp_c, time_min)."""
    temp_c, time_min = _extract_temperature_and_time_min(recipe)

    if not (700.0 <= temp_c <= 1300.0):
        raise ValueError(
            f"DiffusionRecipe {recipe.id} temp_c must be in [700, 1300] °C; got {temp_c}"
        )
    if not (0.0 < time_min <= 24 * 60):
        raise ValueError(
            f"DiffusionRecipe {recipe.id} time_min must be in (0, 1440] min; got {time_min}"
        )
    if recipe.dopant not in DOPANT_DIFFUSION_PARAMS:
        raise ValueError(
            f"DiffusionRecipe {recipe.id} dopant={recipe.dopant} has no diffusion "
            f"parameters tabulated in DOPANT_DIFFUSION_PARAMS."
        )

    return temp_c, time_min


# ============================================================================
# Run Execution
# ============================================================================


@app.task(base=DiffusionTask, bind=True, max_retries=3)
def execute_diffusion_run(self, run_id: str):
    """Execute a diffusion run. Solves Fick's 2nd law over the recipe's
    time-temperature profile to produce the dopant concentration depth
    profile, then derives junction depth + sheet resistance for storage
    on a DiffusionResult per wafer.
    """
    logger.info(f"Starting diffusion run execution: {run_id}")

    try:
        from sqlalchemy.orm import Session
        from .worker_db import WorkerSessionLocal as SessionLocal

        db: Session = SessionLocal()

        try:
            run = db.query(DiffusionRun).filter(DiffusionRun.id == UUID(run_id)).first()
            if not run:
                logger.error(f"Run {run_id} not found")
                return {"status": "error", "message": "Run not found"}

            recipe = db.query(DiffusionRecipe).filter(DiffusionRecipe.id == run.recipe_id).first()
            if not recipe:
                run.status = RunStatus.FAILED
                run.error_message = f"Recipe {run.recipe_id} not found"
                run.end_time = datetime.utcnow()
                db.commit()
                return {"status": "error", "message": run.error_message}

            temp_c, time_min = _validate_diffusion_recipe(recipe)

            run.status = RunStatus.RUNNING
            run.start_time = datetime.utcnow()
            db.commit()
            logger.info(
                f"diffusion.run.started run_id={run_id} dopant={recipe.dopant.value} "
                f"T={temp_c}°C t={time_min}min"
            )

            # Pull dopant Arrhenius parameters and surface concentration.
            D0, Ea = DOPANT_DIFFUSION_PARAMS[recipe.dopant]
            Cs = recipe.target_dose_cm2 or 1e20  # surface conc (atoms/cm³)
            t_seconds = time_min * 60.0

            # Solve Fick's 2nd law. dt is chosen for stability + speed
            # at the simulator's spatial resolution.
            depth_nm, conc = quick_solve_constant_D(
                x_max=2000.0,  # 2 μm depth window
                dx=2.0,
                t_final=t_seconds,
                dt=max(1.0, t_seconds / 600.0),
                T=temp_c,
                D0=D0,
                Ea=Ea,
                Cs=Cs,
                NA0=1e15,  # background substrate doping
                refine_surface=True,
            )

            # Junction depth = where concentration crosses background.
            background = 1e15
            below = np.where(conc <= background)[0]
            xj_nm = float(depth_nm[below[0]]) if below.size else float(depth_nm[-1])
            xj_um = xj_nm / 1000.0

            # Crude sheet resistance: Rs = ρ_sq^-1 ≈ 1/(q * μ * dose).
            # Use a simple approximation valid to ~order of magnitude
            # for the 2.3 acceptance criterion's "diffusion concentration
            # profile" check; the production path will replace this with
            # 4PP-based metrology (already wired in DiffusionResult.four_point_probe_data).
            # Integrate the active dose:
            dx_cm = (depth_nm[1] - depth_nm[0]) * 1e-7  # nm → cm
            active_dose_cm2 = float(trapezoid(conc, dx=dx_cm))
            mobility_cm2_vs = 100.0  # rough average for B/P at high doping
            q = 1.602e-19
            sheet_resistance = (
                1.0 / (q * mobility_cm2_vs * active_dose_cm2) if active_dose_cm2 > 0 else None
            )

            # Persist as-run state.
            run.actual_peak_temp_c = temp_c
            run.actual_time_at_temp_min = time_min
            run.actual_ambient = recipe.ambient_gas.value
            run.duration_seconds = (
                (datetime.utcnow() - run.start_time).total_seconds() if run.start_time else None
            )

            # Per-wafer DiffusionResult rows. Wafer-level metrology will
            # overwrite these in production via process_diffusion_results
            # called after 4PP / SIMS measurement; for sim runs the
            # values come from the model.
            for wafer_id_str in run.wafer_ids or []:
                try:
                    wafer_uuid = (
                        UUID(wafer_id_str) if isinstance(wafer_id_str, str) else wafer_id_str
                    )
                except (ValueError, TypeError):
                    wafer_uuid = uuid4()  # placeholder if recipe didn't UUID-ify the wafer id
                result = DiffusionResult(
                    org_id=run.org_id,
                    run_id=run.id,
                    wafer_id=wafer_uuid,
                    sheet_resistance_ohm_per_sq=sheet_resistance,
                    junction_depth_um=xj_um,
                    surface_concentration_cm3=float(conc[0]) if len(conc) else None,
                    peak_concentration_cm3=float(np.max(conc)) if len(conc) else None,
                    dose_cm2=active_dose_cm2,
                    measurement_timestamp=datetime.utcnow(),
                )
                db.add(result)

            run.status = RunStatus.SUCCEEDED
            run.end_time = datetime.utcnow()
            db.commit()

            # Phase 6.2: notifications dropdown feed (fire-and-forget).
            from services.shared.notify import notify_org

            notify_org(
                run.org_id,
                type="run_completed",
                severity="success",
                title=f"Diffusion run {run.run_number} completed",
                message=f"Junction depth {xj_um:.3f} µm",
                entity_type="diffusion_run",
                entity_id=str(run_id),
            )

            logger.info(
                f"diffusion.run.completed run_id={run_id} xj_um={xj_um:.4f} "
                f"Rs={sheet_resistance:.2f if sheet_resistance else 'N/A'} Ω/sq"
                if sheet_resistance
                else f"diffusion.run.completed run_id={run_id} xj_um={xj_um:.4f}"
            )

            return {
                "status": "success",
                "run_id": run_id,
                "started_at": run.start_time.isoformat() if run.start_time else None,
                "ended_at": run.end_time.isoformat() if run.end_time else None,
                "junction_depth_um": xj_um,
                "sheet_resistance_ohm_per_sq": sheet_resistance,
                "active_dose_cm2": active_dose_cm2,
            }

        finally:
            db.close()

    except ValueError as exc:
        # Bad recipe — don't retry.
        logger.error(f"diffusion.run.invalid_recipe run_id={run_id} err={exc}")
        try:
            db = SessionLocal()
            run = db.query(DiffusionRun).filter(DiffusionRun.id == UUID(run_id)).first()
            if run:
                run.status = RunStatus.FAILED
                run.error_message = str(exc)
                run.end_time = datetime.utcnow()
                db.commit()
            db.close()
        except Exception:
            pass
        return {"status": "error", "message": str(exc)}

    except Exception as e:
        logger.exception(f"Error executing diffusion run {run_id}: {e}")
        try:
            db = SessionLocal()
            run = db.query(DiffusionRun).filter(DiffusionRun.id == UUID(run_id)).first()
            if run:
                run.status = RunStatus.FAILED
                run.end_time = datetime.utcnow()
                run.error_message = str(e)[:500]
                db.commit()
            db.close()
        except Exception:
            pass
        raise self.retry(exc=e, countdown=60)


@app.task(base=DiffusionTask, bind=True)
def process_diffusion_results(self, run_id: str):
    """Aggregate per-wafer DiffusionResult rows into run-level summary
    metrics: mean ± std for sheet resistance and junction depth,
    pass/fail against recipe targets.

    SPC chart updates and notification dispatch are deferred to
    Phase 5 (observability).
    """
    logger.info(f"Processing diffusion results for run: {run_id}")

    from sqlalchemy.orm import Session
    from .worker_db import WorkerSessionLocal as SessionLocal

    db: Session = SessionLocal()
    try:
        run = db.query(DiffusionRun).filter(DiffusionRun.id == UUID(run_id)).first()
        if not run:
            return {"status": "error", "message": "Run not found"}

        recipe = db.query(DiffusionRecipe).filter(DiffusionRecipe.id == run.recipe_id).first()

        results = db.query(DiffusionResult).filter(DiffusionResult.run_id == run.id).all()
        if not results:
            return {"status": "skipped", "message": "No DiffusionResult rows", "run_id": run_id}

        rsh = [
            r.sheet_resistance_ohm_per_sq
            for r in results
            if r.sheet_resistance_ohm_per_sq is not None
        ]
        xj = [r.junction_depth_um for r in results if r.junction_depth_um is not None]

        rsh_mean = float(np.mean(rsh)) if rsh else None
        rsh_std = float(np.std(rsh, ddof=1)) if len(rsh) > 1 else 0.0
        xj_mean = float(np.mean(xj)) if xj else None
        xj_std = float(np.std(xj, ddof=1)) if len(xj) > 1 else 0.0

        # Pass/fail vs recipe targets.
        pass_fail: Optional[bool] = None
        if recipe and recipe.target_sheet_resistance_ohm_per_sq and rsh_mean is not None:
            target = recipe.target_sheet_resistance_ohm_per_sq
            pass_fail = abs(rsh_mean - target) / target <= 0.10  # ±10% gate

        # Update each result with uniformity stats now that we know the
        # cohort.
        if rsh_mean and rsh_std:
            for r in results:
                if r.sheet_resistance_ohm_per_sq is not None:
                    r.sheet_resistance_std_pct = (rsh_std / rsh_mean) * 100.0
                    r.pass_fail = pass_fail
        db.commit()

        result = {
            "status": "success",
            "run_id": run_id,
            "wafer_count": len(results),
            "sheet_resistance_mean_ohm_per_sq": rsh_mean,
            "sheet_resistance_std_pct": (rsh_std / rsh_mean * 100.0) if rsh_mean else None,
            "junction_depth_mean_um": xj_mean,
            "junction_depth_std_um": xj_std,
            "pass_fail": pass_fail,
        }
        logger.info(f"diffusion.results.processed {result}")
        return result

    finally:
        db.close()

"""Tenant-scoped CVD simulation checks and publication, without driver or Celery imports."""

import logging

from fastapi import HTTPException
from sqlalchemy import select, update

from services.shared.tenancy import set_session_tenant

from ..models.cvd import CVDProcessMode, CVDRecipe, CVDRun, EnergyMode, PressureMode, RunStatus
from .cvd_results import instrument_status

logger = logging.getLogger(__name__)
ACTIVE = (RunStatus.RUNNING, RunStatus.QUEUED, RunStatus.PAUSED)
PENDING = "CVD_DELIVERY_PENDING"

# These are the material models actually implemented in the two simulators.
# In particular, avoid the plasma model's generic rate for unknown materials.
_MATERIALS = {
    (PressureMode.LPCVD, EnergyMode.THERMAL): {"Si", "Si3N4"},
    (PressureMode.PECVD, EnergyMode.PLASMA): {"SiO2", "Si3N4", "SiN"},
}


def check_run_inputs(db, incoming, org, *, claiming=False):
    """Check at submission and again inside the transaction claiming a queued run."""
    from services.shared.db.models import Instrument

    # Lock the same registration in all worker processes. Hold this lock through
    # the active-run check and status transition, never during the simulation.
    tool = db.scalar(
        select(Instrument)
        .where(Instrument.organization_id == org, Instrument.id == incoming.instrument_id)
        .with_for_update()
    )
    if tool is None:
        raise HTTPException(404, "Instrument not found")
    if instrument_status(tool.status) != "online":
        raise HTTPException(409, "Instrument is not registered as online")
    recipe = db.scalar(
        select(CVDRecipe)
        .where(CVDRecipe.org_id == org, CVDRecipe.id == incoming.cvd_recipe_id)
        .with_for_update()
    )
    if not recipe:
        raise HTTPException(404, "Recipe not found")
    if recipe.status != "approved":
        raise HTTPException(409, "Choose an approved recipe")
    if recipe.process_mode_id != incoming.process_mode_id:
        raise HTTPException(422, "Recipe and process mode do not match")
    mode = db.scalar(
        select(CVDProcessMode).where(
            CVDProcessMode.org_id == org, CVDProcessMode.id == incoming.process_mode_id
        )
    )
    if mode is None:
        raise HTTPException(404, "Process mode not found")

    # Siblings in the same batch are queued together but may only run one at a time.
    conflicts = (RunStatus.RUNNING, RunStatus.PAUSED) if claiming else ACTIVE
    if (
        db.scalar(
            select(CVDRun.id)
            .where(
                CVDRun.org_id == org,
                CVDRun.instrument_id == incoming.instrument_id,
                CVDRun.status.in_(conflicts),
            )
            .limit(1)
        )
        is not None
    ):
        raise HTTPException(409, "This instrument already has a CVD run in progress")
    material = (recipe.film_target or "").strip() or (recipe.film_material or "").strip()
    supported = _MATERIALS.get((mode.pressure_mode, mode.energy_mode))
    if not supported:
        raise HTTPException(422, "CVD simulation only supports thermal LPCVD and plasma PECVD")
    if material not in supported:
        raise HTTPException(
            422,
            "Choose a recipe for a supported film in this mode ("
            + ", ".join(sorted(supported))
            + ").",
        )
    return recipe, mode, material


def queued_runs(org_id, identifiers):
    """Every delivery update is conditional: never undo a worker claim or a terminal state."""
    # Do not use ORM RETURNING for this update. The caller checks the affected
    # row count before publishing and has already captured the response.
    return (
        update(CVDRun)
        .where(
            CVDRun.org_id == org_id,
            CVDRun.id.in_(identifiers),
            CVDRun.status == RunStatus.QUEUED,
        )
        .execution_options(synchronize_session=False)
    )


def commit_and_dispatch(db, identifiers, send, *, org_id):
    """Publish an ordered batch as a single simulation task after committing the IDs.

    The pending marker distinguishes a crash between commit and broker confirmation
    from a confirmed queue entry. On ambiguous publication, block unclaimed records
    so a late message cannot launch them. Never automatically publish again.
    """
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise HTTPException(422, "Expected distinct CVD run IDs")
    waiting = queued_runs(org_id, identifiers).where(CVDRun.celery_task_id.is_(None))
    pending = db.execute(
        waiting.where(CVDRun.error_code.is_(None)).values(
            error_code=PENDING, error_message="Simulation queue delivery pending confirmation"
        )
    )
    if pending.rowcount != len(identifiers):
        db.rollback()
        raise HTTPException(409, "CVD run records are no longer eligible for dispatch")
    db.commit()

    ids = list(map(str, identifiers))
    undelivered = waiting.where(CVDRun.error_code == PENDING)
    try:
        receipt = send(ids[0], str(org_id), ids[1:])
        task_id = receipt.id
        if not task_id:
            raise ValueError("No task ID in queue receipt")
    except Exception as exc:
        try:
            set_session_tenant(db, str(org_id))
            db.execute(
                undelivered.values(
                    status=RunStatus.BLOCKED,
                    error_code="CVD_DELIVERY_UNCONFIRMED",
                    error_message="Queue delivery unconfirmed. Review the saved run before retrying.",
                )
            )
            db.commit()
        except Exception:
            db.rollback()
            logger.exception("Unable to record unconfirmed CVD simulation delivery")
        raise HTTPException(
            503,
            "Run records saved. Queue delivery is unconfirmed. Review run history before retrying. "
            + ", ".join(ids),
        ) from exc

    # The broker may deliver before returning its receipt. Only annotate records
    # still waiting for confirmation. Do not turn a tracking error into a resubmit.
    try:
        set_session_tenant(db, str(org_id))
        db.execute(undelivered.values(celery_task_id=task_id, error_code=None, error_message=None))
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Simulation task %s accepted but receipt tracking failed", task_id)

"""
CVD Platform - FastAPI Routers
REST API endpoints for all CVD operations
"""

from datetime import datetime
from typing import List, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status, WebSocket
from sqlalchemy import and_, cast, or_, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

import logging
import sys
from pathlib import Path

# Add services/shared to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "shared"))

from db.deps import (
    get_tenant_db,
    get_current_user,
    require_engineer_or_above,
    require_pi_or_admin,
)
from db.models import User
from ..models.cvd import (
    CVDProcessMode,
    CVDRecipe,
    CVDRun,
    CVDTelemetry,
    CVDResult,
    CVDSPCSeries,
    CVDSPCPoint,
    # Aliased: schemas.cvd also exports a `RunStatus` (imported below) which
    # would shadow this. The DB-column comparison in get_tool_status must use
    # the ORM model's enum, so keep an unambiguous handle on it.
    RunStatus as RunStatusModel,
)
from ..tasks.cvd_tasks import execute_cvd_run
from .cvd_stream import stream_recorded
from . import cvd_review, cvd_spc
from .cvd_queue import ACTIVE as _ACTIVE_RUN_STATES, check_run_inputs, commit_and_dispatch
from .cvd_results import (
    inactive_tool_state,
    instrument_status,
    recipe_values,
    recipe_view,
    result_view,
    run_view,
    submitted_result,
)
from ..schemas.cvd import (
    CVDProcessModeCreate,
    CVDProcessModeUpdate,
    CVDProcessModeSchema,
    CVDRecipeCreate,
    CVDRecipeUpdate,
    CVDRecipeSchema,
    CVDRecipeApproval,
    CVDRecipeReview,
    CVDRunCreate,
    CVDRunUpdate,
    CVDRunSchema,
    CVDRunQuery,
    CVDTelemetryCreate,
    CVDTelemetrySchema,
    CVDTelemetryBulkCreate,
    CVDResultCreate,
    CVDResultSchema,
    CVDSPCSeriesCreate,
    CVDSPCSeriesSchema,
    CVDSPCPointCreate,
    CVDSPCPointSchema,
    CVDAnalyticsRequest,
    CVDAnalyticsResponse,
    CVDBatchRunCreate,
    CVDBatchRunResponse,
    RunStatus,
)

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/v1/cvd", tags=["CVD Platform"])


# ============================================================================
# Authentication & Authorization
# ============================================================================
# Authentication dependencies are imported from services.shared.db.deps:
# - get_current_user: Require valid JWT token
# - require_engineer_or_above: Require engineer, PI, or admin role
# - require_admin: Require admin role only
# - get_org_session: Automatic organization-level data filtering


# CVDRunCreate (schema) and CVDRun (ORM) have drifted: the schema carries
# fields like lot_id/wafer_ids/notes that the model has no columns for, so a
# naive **model_dump() spread raises "invalid keyword argument" -> 500 on
# every run creation. Constrain the spread to real columns and preserve any
# unmapped-but-meaningful fields inside custom_metadata (JSONB) so client
# data is never silently dropped. Full schema/model reconciliation is Phase 2.
_CVD_RUN_COLUMNS = {c.key for c in CVDRun.__table__.columns}


def _cvd_run_payload(run: CVDRunCreate) -> dict:
    data = run.model_dump(exclude={"org_id"}, exclude_none=True)
    payload = {k: v for k, v in data.items() if k in _CVD_RUN_COLUMNS}
    extras = {k: v for k, v in data.items() if k not in _CVD_RUN_COLUMNS}
    if extras:
        payload["custom_metadata"] = {**(payload.get("custom_metadata") or {}), **extras}
    # run_number is NOT NULL on the model but optional in the schema —
    # generate a human-readable identifier when the client doesn't send one.
    if not payload.get("run_number"):
        payload["run_number"] = f"CVD-{datetime.utcnow():%Y%m%d}-{uuid4().hex[:8].upper()}"
    return payload


# ============================================================================
# Process Modes
# ============================================================================


@router.post(
    "/process-modes", response_model=CVDProcessModeSchema, status_code=status.HTTP_201_CREATED
)
def create_process_mode(
    process_mode: CVDProcessModeCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a new CVD process mode (requires engineer role or above)"""
    try:
        # Create process mode with user's organization
        # exclude the client-supplied org_id (token org is authoritative;
        # spreading it alongside the explicit kwarg was a duplicate-kwarg
        # TypeError -> 500 on EVERY create).
        db_process_mode = CVDProcessMode(
            **process_mode.model_dump(exclude={"org_id"}), org_id=current_user.organization_id
        )
        db.add(db_process_mode)
        # The tenant setting lasts for this transaction. Serialize before commit.
        db.flush()
        db.refresh(db_process_mode)
        response = CVDProcessModeSchema.model_validate(db_process_mode)
        db.commit()
        logger.info("Saved CVD process mode %s", response.id)
        return response

    except Exception as e:
        db.rollback()
        logger.exception("Error creating CVD process mode")
        raise HTTPException(500, "Could not save the process mode") from e


@router.get("/process-modes", response_model=List[CVDProcessModeSchema])
def list_process_modes(
    pressure_mode: Optional[str] = None,
    energy_mode: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """List CVD process modes with filters (filtered by user's organization)"""
    try:
        query = select(CVDProcessMode)

        # Apply organization filter (enforced)
        filters = [CVDProcessMode.org_id == current_user.organization_id]

        # Apply optional filters
        if pressure_mode:
            filters.append(CVDProcessMode.pressure_mode == pressure_mode)
        if energy_mode:
            filters.append(CVDProcessMode.energy_mode == energy_mode)

        query = query.where(and_(*filters))
        query = (
            query.order_by(CVDProcessMode.created_at.desc(), CVDProcessMode.id)
            .offset(skip)
            .limit(limit)
        )

        result = db.execute(query)
        process_modes = result.scalars().all()

        logger.info(f"User {current_user.email} listed {len(process_modes)} process modes")
        return process_modes

    except Exception as e:
        logger.exception("Error listing CVD process modes")
        raise HTTPException(500, "Could not list process modes") from e


@router.get("/process-modes/{process_mode_id}", response_model=CVDProcessModeSchema)
def get_process_mode(
    process_mode_id: UUID,
    db: Session = Depends(get_tenant_db),
    current_user=Depends(get_current_user),
):
    """Get a specific process mode by ID. Multi-tenancy guard (4.3): filtered on org."""
    try:
        query = select(CVDProcessMode).where(
            CVDProcessMode.id == process_mode_id,
            CVDProcessMode.org_id == current_user.organization_id,
        )
        result = db.execute(query)
        process_mode = result.scalar_one_or_none()

        if not process_mode:
            # 404 (not 403) so cross-org existence isn't leaked.
            raise HTTPException(status_code=404, detail="Process mode not found")

        return process_mode

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error reading CVD process mode %s", process_mode_id)
        raise HTTPException(500, "Could not load the process mode") from e


@router.patch("/process-modes/{process_mode_id}", response_model=CVDProcessModeSchema)
def update_process_mode(
    process_mode_id: UUID,
    update_data: CVDProcessModeUpdate,
    db: Session = Depends(get_tenant_db),
    current_user=Depends(require_engineer_or_above),
):
    """A mode remains editable until a recipe referencing it is approved."""
    try:
        org = current_user.organization_id
        process_mode = db.scalar(
            select(CVDProcessMode)
            .where(CVDProcessMode.id == process_mode_id, CVDProcessMode.org_id == org)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if process_mode is None:
            raise HTTPException(404, "Process mode not found")

        # Approval locks this same mode before comparing the review revision.
        # Check for committed approvals in a new statement after taking the
        # lock. Do not invert the approval path's recipe -> mode lock order.
        approved = db.scalar(
            select(CVDRecipe.id)
            .where(
                CVDRecipe.org_id == org,
                CVDRecipe.process_mode_id == process_mode_id,
                CVDRecipe.status == "approved",
            )
            .limit(1)
        )
        if approved is not None:
            raise HTTPException(
                409, "An approved recipe uses this mode. Create a new mode to make changes"
            )

        update_dict = update_data.model_dump(exclude_unset=True)
        if "name" in update_dict and not (update_data.name or "").strip():
            raise HTTPException(422, "A process mode name is required")
        for key, value in update_dict.items():
            setattr(process_mode, key, value)

        # The tenant setting lasts for this transaction. Serialize before commit.
        db.flush()
        db.refresh(process_mode)
        response = CVDProcessModeSchema.model_validate(process_mode)
        db.commit()
        logger.info("Saved CVD process mode %s", response.id)
        return response

    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        logger.exception("Error updating CVD process mode %s", process_mode_id)
        raise HTTPException(500, "Could not update the process mode") from exc


# ============================================================================
# Recipes
# ============================================================================


@router.post("/recipes", response_model=CVDRecipeSchema, status_code=status.HTTP_201_CREATED)
def create_recipe(
    recipe: CVDRecipeCreate,
    db: Session = Depends(get_tenant_db),
    current_user=Depends(require_engineer_or_above),
):
    """Create a new CVD recipe. Multi-tenancy guard (4.3): org_id from token."""
    try:
        # Verify process mode exists AND belongs to caller's org
        process_mode_query = select(CVDProcessMode).where(
            CVDProcessMode.id == recipe.process_mode_id,
            CVDProcessMode.org_id == current_user.organization_id,
        )
        process_mode_result = db.execute(process_mode_query)
        if not process_mode_result.scalar_one_or_none():
            raise HTTPException(status_code=404, detail="Process mode not found")

        recipe_data = recipe_values(
            recipe, org_id=current_user.organization_id, user_id=current_user.id
        )
        db_recipe = CVDRecipe(**recipe_data)
        db.add(db_recipe)
        db.flush()
        db.refresh(db_recipe)
        response = CVDRecipeSchema.model_validate(recipe_view(db_recipe))
        db.commit()

        logger.info("Created draft CVD recipe %s", response.id)
        return response

    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        logger.exception("Error creating CVD recipe")
        raise HTTPException(status_code=500, detail="Could not save the recipe") from e


@router.get("/recipes", response_model=List[CVDRecipeSchema])
def list_recipes(
    process_mode_id: Optional[UUID] = None,
    search: Optional[str] = None,
    tags: Optional[List[str]] = Query(None),
    is_active: Optional[bool] = None,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_tenant_db),
    current_user=Depends(get_current_user),
):
    """List CVD recipes (auto-scoped to user's organization, 4.3)."""
    try:
        query = select(CVDRecipe).options(
            joinedload(
                CVDRecipe.process_mode.and_(CVDProcessMode.org_id == current_user.organization_id)
            )
        )

        # Multi-tenancy: ALWAYS filter by current user's org. The
        # spoofable `org_id` / `organization_id` query parameters that
        # were here pre-4.3 have been removed.
        filters = [CVDRecipe.org_id == current_user.organization_id]

        if process_mode_id:
            filters.append(CVDRecipe.process_mode_id == process_mode_id)
        if is_active is not None:
            # Only approved recipes are active. Other statuses include archived and deprecated.
            if is_active:
                filters.append(CVDRecipe.status == "approved")
            else:
                filters.append(CVDRecipe.status != "approved")

        if search:
            filters.append(
                or_(
                    CVDRecipe.name.ilike(f"%{search}%"),
                    CVDRecipe.custom_metadata["description"].as_string().ilike(f"%{search}%"),
                )
            )

        if tags:
            # Exact containment in the stored JSONB array, including all requested tags.
            for tag in tags:
                filters.append(cast(CVDRecipe.custom_metadata["tags"], JSONB).contains([tag]))

        if filters:
            query = query.where(and_(*filters))

        query = query.order_by(CVDRecipe.created_at.desc(), CVDRecipe.id).offset(skip).limit(limit)

        result = db.execute(query)
        recipes = result.scalars().unique().all()

        return [recipe_view(recipe) for recipe in recipes]

    except Exception as e:
        logger.exception("Error listing CVD recipes")
        raise HTTPException(500, "Could not list recipes") from e


@router.get("/recipes/{recipe_id}", response_model=CVDRecipeSchema)
def get_recipe(
    recipe_id: UUID,
    db: Session = Depends(get_tenant_db),
    current_user=Depends(get_current_user),
):
    """Get a specific recipe by ID (org-scoped, 4.3)."""
    try:
        query = (
            select(CVDRecipe)
            .where(
                CVDRecipe.id == recipe_id,
                CVDRecipe.org_id == current_user.organization_id,
            )
            .options(
                joinedload(
                    CVDRecipe.process_mode.and_(
                        CVDProcessMode.org_id == current_user.organization_id
                    )
                )
            )
        )
        result = db.execute(query)
        recipe = result.scalar_one_or_none()

        if not recipe:
            raise HTTPException(status_code=404, detail="Recipe not found")

        return recipe_view(recipe)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error reading CVD recipe %s", recipe_id)
        raise HTTPException(500, "Could not load the recipe") from e


@router.get("/recipes/{recipe_id}/review", response_model=CVDRecipeReview)
def get_recipe_review(
    recipe_id: UUID,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_pi_or_admin),
):
    """Review the current draft and mode without changing either."""
    _, snapshot = cvd_review.prepare_review(db, recipe_id, current_user)
    return snapshot


@router.post("/recipes/{recipe_id}/approve", response_model=CVDRecipeSchema)
def approve_recipe(
    recipe_id: UUID,
    decision: CVDRecipeApproval,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_pi_or_admin),
):
    """Approve one reviewed draft for simulation only. This does not start a run."""
    try:
        response = cvd_review.approve(db, recipe_id, current_user, decision)
        db.commit()
        return response
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        logger.exception("Error recording CVD recipe review %s", recipe_id)
        raise HTTPException(500, "Could not save the review") from exc


@router.patch("/recipes/{recipe_id}", response_model=CVDRecipeSchema)
def update_recipe(
    recipe_id: UUID,
    update_data: CVDRecipeUpdate,
    db: Session = Depends(get_tenant_db),
    current_user=Depends(require_engineer_or_above),
):
    """Update a recipe (org-scoped, engineer+ only, 4.3)."""
    try:
        query = (
            select(CVDRecipe)
            .where(
                CVDRecipe.id == recipe_id,
                CVDRecipe.org_id == current_user.organization_id,
            )
            .with_for_update()
        )
        result = db.execute(query)
        recipe = result.scalar_one_or_none()

        if not recipe:
            raise HTTPException(status_code=404, detail="Recipe not found")

        try:
            update_dict = recipe_values(
                update_data,
                org_id=current_user.organization_id,
                user_id=current_user.id,
                existing=recipe,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid recipe changes") from exc
        for key, value in update_dict.items():
            setattr(recipe, key, value)

        db.flush()
        db.refresh(recipe)
        response = CVDRecipeSchema.model_validate(recipe_view(recipe))
        db.commit()

        logger.info("Updated draft CVD recipe %s", recipe_id)
        return response

    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        logger.exception("Error updating CVD recipe %s", recipe_id)
        raise HTTPException(status_code=500, detail="Could not save the recipe") from e


# ============================================================================
# Runs
# ============================================================================


@router.post("/runs", response_model=CVDRunSchema, status_code=status.HTTP_201_CREATED)
def create_run(
    run: CVDRunCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a new CVD run and enqueue for background execution (requires engineer role or above)"""
    try:
        check_run_inputs(db, run, current_user.organization_id)
        payload = _cvd_run_payload(run)
        payload["operator_id"] = current_user.id
        db_run = CVDRun(
            **payload,
            org_id=current_user.organization_id,
            status=RunStatus.QUEUED,
        )
        db.add(db_run)
        # flush+refresh BEFORE commit: refresh-after-commit re-acquires a
        # pool connection whose tenancy GUC may have been reset by a
        # concurrent request's teardown — RLS then hides the just-committed
        # row and this endpoint 500s ("Could not refresh instance").
        db.flush()
        db.refresh(db_run)
        response = CVDRunSchema.model_validate(run_view(db_run))
        commit_and_dispatch(
            db, [db_run.id], execute_cvd_run.delay, org_id=current_user.organization_id
        )
        return response

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating run: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/runs/batch", response_model=CVDBatchRunResponse, status_code=status.HTTP_201_CREATED)
def create_batch_runs(
    batch: CVDBatchRunCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create multiple runs for a batch of wafers and enqueue for execution (requires engineer role or above)"""
    try:
        check_run_inputs(db, batch, current_user.organization_id)
        run_ids = []

        for wafer_id in batch.wafer_ids:
            # (Fixed in Phase 1.1: this used recipe_id/tool_id/organization_id —
            # none of which are CVDRunCreate fields — so EVERY batch call died
            # on pydantic validation before reaching the DB.)
            run_data = CVDRunCreate(
                cvd_recipe_id=batch.cvd_recipe_id,
                process_mode_id=batch.process_mode_id,
                instrument_id=batch.instrument_id,
                lot_id=batch.lot_id,
                wafer_ids=[wafer_id],
                operator_id=current_user.id,
            )

            db_run = CVDRun(
                **_cvd_run_payload(run_data),
                org_id=current_user.organization_id,
                status=RunStatus.QUEUED,
            )
            db.add(db_run)
            db.flush()  # Get the ID before commit
            run_ids.append(db_run.id)

        response = CVDBatchRunResponse(
            run_ids=run_ids, lot_id=batch.lot_id, total_runs=len(run_ids), status="queued"
        )
        commit_and_dispatch(db, run_ids, execute_cvd_run.delay, org_id=current_user.organization_id)
        return response

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating batch runs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs", response_model=List[CVDRunSchema])
def list_runs(
    query_params: CVDRunQuery = Depends(),
    db: Session = Depends(get_tenant_db),
    current_user=Depends(get_current_user),
):
    """List CVD runs with filters (auto-scoped to user's org, 4.3)."""
    try:
        query = select(CVDRun).options(
            joinedload(CVDRun.recipe),
            joinedload(CVDRun.process_mode),
        )

        # Multi-tenancy: ALWAYS filter by current user's org. The
        # `query_params.org_id` field is ignored even if a caller passes
        # one — the spoofable-org-id-via-query-param shape this code
        # had pre-4.3 is gone.
        filters = [CVDRun.org_id == current_user.organization_id]

        if query_params.process_mode_id:
            filters.append(CVDRun.process_mode_id == query_params.process_mode_id)
        if query_params.cvd_recipe_id:
            filters.append(CVDRun.cvd_recipe_id == query_params.cvd_recipe_id)
        if query_params.instrument_id:
            filters.append(CVDRun.instrument_id == query_params.instrument_id)
        if query_params.status:
            filters.append(CVDRun.status == query_params.status)
        if query_params.lot_id:
            filters.append(CVDRun.custom_metadata["lot_id"].as_string() == query_params.lot_id)

        if query_params.start_date:
            filters.append(CVDRun.created_at >= query_params.start_date)
        if query_params.end_date:
            filters.append(CVDRun.created_at <= query_params.end_date)

        if filters:
            query = query.where(and_(*filters))

        field = getattr(CVDRun, query_params.sort_by)
        order = field.desc() if query_params.sort_desc else field.asc()
        query = query.order_by(order, CVDRun.id)

        query = query.offset(query_params.skip).limit(query_params.limit)

        result = db.execute(query)
        runs = result.scalars().unique().all()

        return [run_view(run) for run in runs]

    except Exception as e:
        logger.exception(f"Error listing runs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs/{run_id}", response_model=CVDRunSchema)
def get_run(
    run_id: UUID,
    db: Session = Depends(get_tenant_db),
    current_user=Depends(get_current_user),
):
    """Get a specific run by ID (org-scoped, 4.3)."""
    try:
        query = (
            select(CVDRun)
            .where(
                CVDRun.id == run_id,
                CVDRun.org_id == current_user.organization_id,
            )
            .options(
                joinedload(CVDRun.recipe),
                joinedload(CVDRun.process_mode),
            )
        )
        result = db.execute(query)
        run = result.scalar_one_or_none()

        if not run:
            raise HTTPException(status_code=404, detail="Run not found")

        return run_view(run)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error getting run: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/runs/{run_id}", response_model=CVDRunSchema)
def update_run(
    run_id: UUID,
    update_data: CVDRunUpdate,
    db: Session = Depends(get_tenant_db),
    current_user=Depends(require_engineer_or_above),
):
    """Update a run (org-scoped, engineer+ only, 4.3)."""
    try:
        run = db.scalar(
            select(CVDRun)
            .where(CVDRun.id == run_id, CVDRun.org_id == current_user.organization_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if run is None:
            raise HTTPException(404, "Run not found")
        if run.custom_metadata is not None and not isinstance(run.custom_metadata, dict):
            raise HTTPException(409, "Run metadata must be reconciled before editing")
        changes = update_data.model_dump(exclude_unset=True)
        if run.status in _ACTIVE_RUN_STATES and changes.keys() - {"notes"}:
            raise HTTPException(409, "Only notes can be edited on an active run")
        run.custom_metadata = {**(run.custom_metadata or {}), **changes}

        db.flush()
        db.refresh(run)
        response = CVDRunSchema.model_validate(run_view(run))
        db.commit()
        logger.info("Updated run %s, status %s", run_id, response.status)
        return response

    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error updating run: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Telemetry
# ============================================================================


def _owned_telemetry_run(db: Session, run_id: UUID, org_id: UUID) -> None:
    parent = db.scalar(
        select(CVDRun.id)
        .where(CVDRun.id == run_id, CVDRun.org_id == org_id)
        .with_for_update(read=True, key_share=True)
    )
    if parent is None:
        raise HTTPException(404, "Run not found")


@router.post("/telemetry", response_model=CVDTelemetrySchema, status_code=status.HTTP_201_CREATED)
def create_telemetry(
    telemetry: CVDTelemetryCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a single telemetry point (requires engineer role or above)"""
    try:
        _owned_telemetry_run(db, telemetry.cvd_run_id, current_user.organization_id)
        db_telemetry = CVDTelemetry(**telemetry.model_dump(), org_id=current_user.organization_id)
        db.add(db_telemetry)
        db.flush()
        db.refresh(db_telemetry)
        response = CVDTelemetrySchema.model_validate(db_telemetry)
        db.commit()
        return response

    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating telemetry: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/telemetry/bulk", status_code=status.HTTP_201_CREATED)
def create_telemetry_bulk(
    bulk_data: CVDTelemetryBulkCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Bulk insert telemetry points (requires engineer role or above)"""
    try:
        _owned_telemetry_run(db, bulk_data.run_id, current_user.organization_id)
        db_telemetry_list = [
            CVDTelemetry(**point.model_dump(), org_id=current_user.organization_id)
            for point in bulk_data.data_points
        ]

        db.add_all(db_telemetry_list)
        db.commit()

        logger.info(
            f"Bulk inserted {len(db_telemetry_list)} telemetry points for run {bulk_data.run_id}"
        )

        return {"status": "success", "count": len(db_telemetry_list)}

    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error bulk creating telemetry: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/telemetry/run/{run_id}", response_model=List[CVDTelemetrySchema])
def get_telemetry_for_run(
    run_id: UUID,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(10000, ge=1, le=10000),
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """Get telemetry data for a run"""
    try:
        query = (
            select(CVDTelemetry)
            .join(CVDRun, CVDRun.id == CVDTelemetry.cvd_run_id)
            .where(
                CVDTelemetry.cvd_run_id == run_id,
                CVDTelemetry.org_id == current_user.organization_id,
                CVDRun.org_id == current_user.organization_id,
            )
        )

        if start_time:
            query = query.where(CVDTelemetry.ts >= start_time)
        if end_time:
            query = query.where(CVDTelemetry.ts <= end_time)

        query = query.order_by(CVDTelemetry.ts.asc(), CVDTelemetry.id).offset(skip).limit(limit)

        result = db.execute(query)
        telemetry = result.scalars().all()

        return telemetry

    except Exception as e:
        logger.exception(f"Error getting telemetry: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.websocket("/ws/telemetry/{run_id}")
async def websocket_telemetry_stream(
    websocket: WebSocket,
    run_id: UUID,
    token: Optional[str] = Query(None),
):
    """Read persisted telemetry for an authorized run. Never initiate a run."""
    await stream_recorded(websocket, run_id, token)


# ============================================================================
# Results
# ============================================================================


@router.post("/results", response_model=CVDResultSchema, status_code=status.HTTP_201_CREATED)
def create_result(
    result: CVDResultCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Record one submitted result for an existing run in the caller's organization."""
    org_id = current_user.organization_id
    try:
        # Serialize edits to custom_metadata as well as the one-row result slot.
        run = db.execute(
            select(CVDRun)
            .where(CVDRun.id == result.run_id, CVDRun.org_id == org_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if run.status != RunStatusModel.SUCCEEDED:
            raise HTTPException(409, "Results require a successfully completed run")
        existing = db.execute(
            select(CVDResult.id).where(CVDResult.cvd_run_id == run.id, CVDResult.org_id == org_id)
        ).scalar_one_or_none()
        if existing is not None:
            raise HTTPException(status_code=409, detail="This run already has a result")
        recipe = None
        if result.film_material is None:
            recipe = db.execute(
                select(CVDRecipe).where(
                    CVDRecipe.id == run.cvd_recipe_id, CVDRecipe.org_id == org_id
                )
            ).scalar_one_or_none()
        try:
            columns, metadata = submitted_result(
                result,
                run,
                result_id=uuid4(),
                org_id=org_id,
                user_id=current_user.id,
                recipe=recipe,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        db_result = CVDResult(**columns)
        run.custom_metadata = metadata
        db.add(db_result)
        db.flush()
        db.refresh(db_result)
        response = CVDResultSchema.model_validate(result_view(db_result, run))
        db.commit()
        logger.info("Created CVD result %s for run %s", response.id, response.run_id)
        return response
    except HTTPException:
        db.rollback()
        raise
    except IntegrityError as exc:
        # A background writer may have inserted a result after our read.
        db.rollback()
        if (getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)) == "23505":
            raise HTTPException(status_code=409, detail="This run already has a result") from exc
        logger.exception("CVD result integrity error for run %s", result.run_id)
        raise HTTPException(status_code=500, detail="Could not save the result") from exc
    except Exception as exc:
        db.rollback()
        logger.exception("Error creating CVD result for run %s", result.run_id)
        raise HTTPException(status_code=500, detail="Could not save the result") from exc


@router.get("/results/run/{run_id}", response_model=List[CVDResultSchema])
def get_results_for_run(
    run_id: UUID,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """Return zero or one results in the existing list response."""
    org_id = current_user.organization_id
    try:
        # Read the result and its provenance in the same database snapshot.
        pair = db.execute(
            select(CVDRun, CVDResult)
            .outerjoin(
                CVDResult,
                and_(CVDResult.cvd_run_id == CVDRun.id, CVDResult.org_id == org_id),
            )
            .where(CVDRun.id == run_id, CVDRun.org_id == org_id)
        ).one_or_none()
        if pair is None:
            raise HTTPException(status_code=404, detail="Run not found")
        run, row = pair
        return [] if row is None else [result_view(row, run)]
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error reading CVD result for run %s", run_id)
        raise HTTPException(status_code=500, detail="Could not read the result") from exc


@router.get("/results/{result_id}", response_model=CVDResultSchema)
def get_result(
    result_id: UUID,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """Read an individual result and its provenance in the caller's organization."""
    org_id = current_user.organization_id
    pair = db.execute(
        select(CVDResult, CVDRun)
        .join(CVDRun, CVDRun.id == CVDResult.cvd_run_id)
        .where(
            CVDResult.id == result_id,
            CVDResult.org_id == org_id,
            CVDRun.org_id == org_id,
        )
    ).one_or_none()
    if pair is None:
        raise HTTPException(status_code=404, detail="Result not found")
    row, run = pair
    return result_view(row, run)


# ============================================================================
# SPC
# ============================================================================


@router.post("/spc/series", response_model=CVDSPCSeriesSchema, status_code=status.HTTP_201_CREATED)
def create_spc_series(
    series: CVDSPCSeriesCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a series for individual observations in the current organization."""
    from services.shared.db.models import Instrument

    org = current_user.organization_id
    if series.process_mode_id and not db.scalar(
        select(CVDProcessMode.id).where(
            CVDProcessMode.id == series.process_mode_id, CVDProcessMode.org_id == org
        )
    ):
        raise HTTPException(404, "Process mode not found")
    if series.instrument_id and not db.scalar(
        select(Instrument.id).where(
            Instrument.id == series.instrument_id, Instrument.organization_id == org
        )
    ):
        raise HTTPException(404, "Instrument not found")
    row = CVDSPCSeries(**cvd_spc.series_values(series, org))
    db.add(row)
    db.flush()
    db.refresh(row)
    response = CVDSPCSeriesSchema.model_validate(cvd_spc.series_view(row))
    db.commit()
    return response


@router.get("/spc/series", response_model=List[CVDSPCSeriesSchema])
def list_spc_series(
    process_mode_id: Optional[UUID] = None,
    metric_name: Optional[str] = None,
    cvd_recipe_id: Optional[UUID] = None,
    recipe_id: Optional[UUID] = None,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """Count only points linked to a matching run when a recipe is selected."""
    recipe = cvd_spc.checked_recipe(cvd_recipe_id, recipe_id)
    query = cvd_spc.matching_series(
        current_user.organization_id, process_mode_id, metric_name, recipe
    )
    return [
        cvd_spc.series_view(row, total, violations, filtered=recipe is not None)
        for row, total, violations in db.execute(query)
    ]


@router.post("/spc/points", response_model=CVDSPCPointSchema, status_code=status.HTTP_201_CREATED)
def create_spc_point(
    point: CVDSPCPointCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Record a supplied reading and its original violation flags."""
    org = current_user.organization_id
    series = cvd_spc.require_series(db, org, point.series_id)
    if point.run_id:
        run = db.scalar(select(CVDRun).where(CVDRun.id == point.run_id, CVDRun.org_id == org))
        if run is None:
            raise HTTPException(404, "Run not found")
        if not cvd_spc.matching_series_for_run(series, run):
            raise HTTPException(422, "The run does not match the series instrument or mode")
    if point.timestamp.tzinfo is None:
        raise HTTPException(422, "Timestamp must include a time zone")
    row = CVDSPCPoint(
        series_id=series.id,
        org_id=org,
        cvd_run_id=point.run_id,
        value=point.value,
        ts=point.timestamp,
        violation=point.out_of_control,
        violation_rules=point.violation_rules,
    )
    db.add(row)
    db.flush()
    db.refresh(row)
    response = CVDSPCPointSchema.model_validate(cvd_spc.point_view(row))
    db.commit()
    return response


@router.get("/spc/points/{series_id}", response_model=List[CVDSPCPointSchema])
def get_spc_points(
    series_id: UUID,
    limit: int = Query(default=1000, ge=1, le=10000),
    cvd_recipe_id: Optional[UUID] = None,
    recipe_id: Optional[UUID] = None,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """Take the most recent observations and display them in chronological order."""
    org = current_user.organization_id
    cvd_spc.require_series(db, org, series_id)
    recipe = cvd_spc.checked_recipe(cvd_recipe_id, recipe_id)
    stmt = cvd_spc.matching_points(org, series_id, recipe, limit)
    return [cvd_spc.point_view(row) for row in reversed(db.scalars(stmt).all())]


# ============================================================================
# Analytics
# ============================================================================


@router.post("/analytics", response_model=CVDAnalyticsResponse)
def get_analytics(
    request: CVDAnalyticsRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Summarize results by recording time in UTC, separating films and provenance."""
    from .cvd_overview import analytics

    return analytics(request, db, current_user.organization_id)


# ============================================================================
# Run export + instruments (Phase 6.4)
# ============================================================================


@router.get("/runs/{run_id}/export")
def export_run(
    run_id: UUID,
    format: str = Query("csv", pattern="^(csv|pdf)$"),
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """Download a run's telemetry as CSV or the full run report as PDF.

    Backs the MES Export buttons. Generation is synchronous (runs are
    bounded); when object storage is configured the artifact is also
    uploaded and, for PDFs, stamped on run.report_s3_key.
    """
    from fastapi.responses import FileResponse

    from ..export.run_export import export_cvd_run

    # Org scoping belt-and-braces: RLS via get_tenant_db plus explicit filter.
    owned = (
        db.query(CVDRun.id)
        .filter(CVDRun.id == run_id, CVDRun.org_id == current_user.organization_id)
        .first()
    )
    if owned is None:
        raise HTTPException(status_code=404, detail="Run not found")

    try:
        path, media_type, filename = export_cvd_run(db, run_id, format)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Best-effort persistence to the object store (same helper the report
    # task uses); the download itself never depends on it.
    try:
        from ..tasks.cvd_tasks import _maybe_upload_export

        key = f"cvd-exports/{run_id}/{filename}"
        if _maybe_upload_export(str(path), key, media_type) and format == "pdf":
            db.query(CVDRun).filter(CVDRun.id == run_id).update({CVDRun.report_s3_key: key})
            db.commit()
    except Exception:  # noqa: BLE001 — upload is optional
        pass

    return FileResponse(path, media_type=media_type, filename=filename)


@router.get("/instruments")
def list_instruments(
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """The org's instruments — feeds the New Run dialog's tool select."""
    from services.shared.db.models import Instrument

    rows = (
        db.query(Instrument)
        .filter(Instrument.organization_id == current_user.organization_id)
        .order_by(Instrument.name)
        .all()
    )
    return [
        {
            "id": str(r.id),
            "name": r.name,
            "vendor": r.vendor,
            "model": r.model,
            "status": instrument_status(r.status),
        }
        for r in rows
    ]


@router.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "cvd-platform",
        "timestamp": datetime.utcnow().isoformat(),
    }


# ============================================================================
# Tool Status (for simulator integration)
# ============================================================================


_TOOL_STATE_FROM_RUN = {
    RunStatusModel.RUNNING: "PROCESSING",
    RunStatusModel.QUEUED: "QUEUED",
    RunStatusModel.PAUSED: "PAUSED",
}


@router.get("/tools/{tool_id}/status")
def get_tool_status(
    tool_id: UUID,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """Registered status and run state for an instrument owned by this organization.

    Only an online instrument with no active run can appear idle.
    """
    from services.shared.db.models import Instrument

    tool = (
        db.query(Instrument)
        .filter(
            Instrument.id == tool_id, Instrument.organization_id == current_user.organization_id
        )
        .first()
    )
    if tool is None:
        raise HTTPException(status_code=404, detail="Instrument not found")
    registered = instrument_status(tool.status)
    active = (
        db.query(CVDRun)
        .filter(
            CVDRun.org_id == current_user.organization_id,
            CVDRun.instrument_id == tool_id,
            CVDRun.status.in_(_ACTIVE_RUN_STATES),
        )
        .order_by(CVDRun.start_time.desc().nullslast())
        .first()
    )
    if active is not None:
        return {
            "tool_id": str(tool_id),
            "instrument_status": registered,
            "state": _TOOL_STATE_FROM_RUN.get(active.status, "BUSY"),
            "current_run_id": str(active.id),
            "run_status": active.status.value,
            "job_progress": active.job_progress,
        }

    last = (
        db.query(CVDRun)
        .filter(
            CVDRun.org_id == current_user.organization_id,
            CVDRun.instrument_id == tool_id,
        )
        .order_by(CVDRun.created_at.desc())
        .first()
    )
    return {
        "tool_id": str(tool_id),
        "instrument_status": registered,
        "state": inactive_tool_state(registered),
        "current_run_id": None,
        "last_run_id": str(last.id) if last else None,
        "last_run_status": last.status.value if last else None,
    }

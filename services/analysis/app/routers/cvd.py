"""
CVD Platform - FastAPI Routers
REST API endpoints for all CVD operations
"""

from datetime import datetime
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status, WebSocket, WebSocketDisconnect
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, joinedload

import logging
import sys
from pathlib import Path

# Add services/shared to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "shared"))

from db.deps import (
    get_db,
    get_current_user,
    require_engineer_or_above,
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
from ..drivers.hil_simulator import HILCVDSimulator
from ..schemas.cvd import (
    CVDProcessModeCreate,
    CVDProcessModeUpdate,
    CVDProcessModeSchema,
    CVDRecipeCreate,
    CVDRecipeUpdate,
    CVDRecipeSchema,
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


# ============================================================================
# Process Modes
# ============================================================================


@router.post(
    "/process-modes", response_model=CVDProcessModeSchema, status_code=status.HTTP_201_CREATED
)
def create_process_mode(
    process_mode: CVDProcessModeCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a new CVD process mode (requires engineer role or above)"""
    try:
        # Create process mode with user's organization
        db_process_mode = CVDProcessMode(
            **process_mode.model_dump(), org_id=current_user.organization_id
        )
        db.add(db_process_mode)
        db.commit()
        db.refresh(db_process_mode)

        logger.info(f"User {current_user.email} created process mode: {db_process_mode.id}")
        return db_process_mode

    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating process mode: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/process-modes", response_model=List[CVDProcessModeSchema])
def list_process_modes(
    pressure_mode: Optional[str] = None,
    energy_mode: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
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
        query = query.offset(skip).limit(limit).order_by(CVDProcessMode.created_at.desc())

        result = db.execute(query)
        process_modes = result.scalars().all()

        logger.info(f"User {current_user.email} listed {len(process_modes)} process modes")
        return process_modes

    except Exception as e:
        logger.exception(f"Error listing process modes: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/process-modes/{process_mode_id}", response_model=CVDProcessModeSchema)
def get_process_mode(
    process_mode_id: UUID,
    db: Session = Depends(get_db),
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
        logger.exception(f"Error getting process mode: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/process-modes/{process_mode_id}", response_model=CVDProcessModeSchema)
def update_process_mode(
    process_mode_id: UUID,
    update_data: CVDProcessModeUpdate,
    db: Session = Depends(get_db),
    current_user=Depends(require_engineer_or_above),
):
    """Update a process mode. Multi-tenancy guard (4.3): filtered on org; engineer+ only."""
    try:
        query = select(CVDProcessMode).where(
            CVDProcessMode.id == process_mode_id,
            CVDProcessMode.org_id == current_user.organization_id,
        )
        result = db.execute(query)
        process_mode = result.scalar_one_or_none()

        if not process_mode:
            raise HTTPException(status_code=404, detail="Process mode not found")

        # Update fields
        update_dict = update_data.model_dump(exclude_unset=True)
        for key, value in update_dict.items():
            setattr(process_mode, key, value)

        db.commit()
        db.refresh(process_mode)

        logger.info(f"Updated process mode: {process_mode_id} by user_id={current_user.id}")
        return process_mode

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error updating process mode: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Recipes
# ============================================================================


@router.post("/recipes", response_model=CVDRecipeSchema, status_code=status.HTTP_201_CREATED)
def create_recipe(
    recipe: CVDRecipeCreate,
    db: Session = Depends(get_db),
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

        # Force org_id from authenticated user; reject any org_id
        # the request body may try to spoof.
        recipe_data = recipe.model_dump()
        recipe_data["org_id"] = current_user.organization_id
        db_recipe = CVDRecipe(**recipe_data)
        db.add(db_recipe)
        db.commit()
        db.refresh(db_recipe)

        logger.info(f"Created recipe: {db_recipe.id} - {db_recipe.name} (user={current_user.id})")
        return db_recipe

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating recipe: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recipes", response_model=List[CVDRecipeSchema])
def list_recipes(
    process_mode_id: Optional[UUID] = None,
    search: Optional[str] = None,
    tags: Optional[List[str]] = Query(None),
    is_active: Optional[bool] = None,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    """List CVD recipes (auto-scoped to user's organization, 4.3)."""
    try:
        query = select(CVDRecipe).options(joinedload(CVDRecipe.process_mode))

        # Multi-tenancy: ALWAYS filter by current user's org. The
        # spoofable `org_id` / `organization_id` query parameters that
        # were here pre-4.3 have been removed.
        filters = [CVDRecipe.org_id == current_user.organization_id]

        if process_mode_id:
            filters.append(CVDRecipe.process_mode_id == process_mode_id)
        if is_active is not None:
            # Map is_active to status field ('approved' = active, 'draft' = inactive)
            if is_active:
                filters.append(CVDRecipe.status == "approved")
            else:
                filters.append(CVDRecipe.status != "approved")

        if search:
            filters.append(
                or_(
                    CVDRecipe.name.ilike(f"%{search}%"),
                    CVDRecipe.description.ilike(f"%{search}%"),
                )
            )

        if tags:
            # JSONB array contains
            for tag in tags:
                filters.append(CVDRecipe.tags.contains([tag]))

        if filters:
            query = query.where(and_(*filters))

        query = query.offset(skip).limit(limit).order_by(CVDRecipe.created_at.desc())

        result = db.execute(query)
        recipes = result.scalars().unique().all()

        return recipes

    except Exception as e:
        logger.exception(f"Error listing recipes: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recipes/{recipe_id}", response_model=CVDRecipeSchema)
def get_recipe(
    recipe_id: UUID,
    db: Session = Depends(get_db),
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
            .options(joinedload(CVDRecipe.process_mode))
        )
        result = db.execute(query)
        recipe = result.scalar_one_or_none()

        if not recipe:
            raise HTTPException(status_code=404, detail="Recipe not found")

        return recipe

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error getting recipe: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/recipes/{recipe_id}", response_model=CVDRecipeSchema)
def update_recipe(
    recipe_id: UUID,
    update_data: CVDRecipeUpdate,
    db: Session = Depends(get_db),
    current_user=Depends(require_engineer_or_above),
):
    """Update a recipe (org-scoped, engineer+ only, 4.3)."""
    try:
        query = select(CVDRecipe).where(
            CVDRecipe.id == recipe_id,
            CVDRecipe.org_id == current_user.organization_id,
        )
        result = db.execute(query)
        recipe = result.scalar_one_or_none()

        if not recipe:
            raise HTTPException(status_code=404, detail="Recipe not found")

        # Update fields
        update_dict = update_data.model_dump(exclude_unset=True)
        # Strip any attempt to mutate org_id via the request body.
        update_dict.pop("org_id", None)
        update_dict.pop("organization_id", None)
        for key, value in update_dict.items():
            setattr(recipe, key, value)

        db.commit()
        db.refresh(recipe)

        logger.info(f"Updated recipe: {recipe_id} by user_id={current_user.id}")
        return recipe

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error updating recipe: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Runs
# ============================================================================


@router.post("/runs", response_model=CVDRunSchema, status_code=status.HTTP_201_CREATED)
def create_run(
    run: CVDRunCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a new CVD run and enqueue for background execution (requires engineer role or above)"""
    try:
        # Verify recipe exists and belongs to user's organization
        recipe_query = select(CVDRecipe).where(
            CVDRecipe.id == run.cvd_recipe_id, CVDRecipe.org_id == current_user.organization_id
        )
        recipe_result = db.execute(recipe_query)
        recipe = recipe_result.scalar_one_or_none()
        if not recipe:
            raise HTTPException(status_code=404, detail="Recipe not found or access denied")

        # Create run with user's organization
        db_run = CVDRun(
            **run.model_dump(), org_id=current_user.organization_id, status=RunStatus.QUEUED
        )
        db.add(db_run)
        db.commit()
        db.refresh(db_run)

        # Enqueue run for execution via Celery
        task = execute_cvd_run.delay(str(db_run.id))

        logger.info(
            f"User {current_user.email} created CVD run {db_run.id}, enqueued as task {task.id}"
        )
        return db_run

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating run: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/runs/batch", response_model=CVDBatchRunResponse, status_code=status.HTTP_201_CREATED)
def create_batch_runs(
    batch: CVDBatchRunCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create multiple runs for a batch of wafers and enqueue for execution (requires engineer role or above)"""
    try:
        run_ids = []
        task_ids = []

        for wafer_id in batch.wafer_ids:
            run_data = CVDRunCreate(
                recipe_id=batch.cvd_recipe_id,
                process_mode_id=batch.process_mode_id,
                tool_id=batch.instrument_id,
                organization_id=current_user.organization_id,  # Use user's org
                lot_id=batch.lot_id,
                wafer_ids=[wafer_id],
                operator_id=current_user.id,  # Use current user as operator
            )

            db_run = CVDRun(
                **run_data.model_dump(),
                org_id=current_user.organization_id,
                status=RunStatus.QUEUED,
            )
            db.add(db_run)
            db.flush()  # Get the ID before commit
            run_ids.append(db_run.id)

            # Enqueue each run
            task = execute_cvd_run.delay(str(db_run.id))
            task_ids.append(task.id)

        db.commit()

        logger.info(
            f"User {current_user.email} created batch of {len(run_ids)} runs for lot {batch.lot_id}, "
            f"enqueued {len(task_ids)} tasks"
        )

        return CVDBatchRunResponse(
            run_ids=run_ids,
            lot_id=batch.lot_id,
            total_runs=len(run_ids),
            status="queued",
        )

    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating batch runs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs", response_model=List[CVDRunSchema])
def list_runs(
    query_params: CVDRunQuery = Depends(),
    db: Session = Depends(get_db),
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
            filters.append(CVDRun.lot_id == query_params.lot_id)

        if query_params.start_date:
            filters.append(CVDRun.created_at >= query_params.start_date)
        if query_params.end_date:
            filters.append(CVDRun.created_at <= query_params.end_date)

        if filters:
            query = query.where(and_(*filters))

        # Sorting
        if query_params.sort_desc:
            query = query.order_by(getattr(CVDRun, query_params.sort_by).desc())
        else:
            query = query.order_by(getattr(CVDRun, query_params.sort_by).asc())

        query = query.offset(query_params.skip).limit(query_params.limit)

        result = db.execute(query)
        runs = result.scalars().unique().all()

        return runs

    except Exception as e:
        logger.exception(f"Error listing runs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs/{run_id}", response_model=CVDRunSchema)
def get_run(
    run_id: UUID,
    db: Session = Depends(get_db),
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

        return run

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error getting run: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/runs/{run_id}", response_model=CVDRunSchema)
def update_run(
    run_id: UUID,
    update_data: CVDRunUpdate,
    db: Session = Depends(get_db),
    current_user=Depends(require_engineer_or_above),
):
    """Update a run (org-scoped, engineer+ only, 4.3)."""
    try:
        query = select(CVDRun).where(
            CVDRun.id == run_id,
            CVDRun.org_id == current_user.organization_id,
        )
        result = db.execute(query)
        run = result.scalar_one_or_none()

        if not run:
            raise HTTPException(status_code=404, detail="Run not found")

        # Update fields. Strip any attempt to mutate org_id.
        update_dict = update_data.model_dump(exclude_unset=True)
        update_dict.pop("org_id", None)
        update_dict.pop("organization_id", None)
        for key, value in update_dict.items():
            setattr(run, key, value)

        # Calculate duration if end_time is set
        if run.start_time and run.end_time:
            run.duration_seconds = (run.end_time - run.start_time).total_seconds()

        db.commit()
        db.refresh(run)

        logger.info(f"Updated run: {run_id}, status: {run.status}")
        return run

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"Error updating run: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Telemetry
# ============================================================================


@router.post("/telemetry", response_model=CVDTelemetrySchema, status_code=status.HTTP_201_CREATED)
def create_telemetry(
    telemetry: CVDTelemetryCreate,
    db: Session = Depends(get_db),
):
    """Create a single telemetry point"""
    try:
        db_telemetry = CVDTelemetry(**telemetry.model_dump())
        db.add(db_telemetry)
        db.commit()
        db.refresh(db_telemetry)

        return db_telemetry

    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating telemetry: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/telemetry/bulk", status_code=status.HTTP_201_CREATED)
def create_telemetry_bulk(
    bulk_data: CVDTelemetryBulkCreate,
    db: Session = Depends(get_db),
):
    """Bulk insert telemetry points"""
    try:
        db_telemetry_list = [CVDTelemetry(**point.model_dump()) for point in bulk_data.data_points]

        db.add_all(db_telemetry_list)
        db.commit()

        logger.info(
            f"Bulk inserted {len(db_telemetry_list)} telemetry points for run {bulk_data.run_id}"
        )

        return {"status": "success", "count": len(db_telemetry_list)}

    except Exception as e:
        db.rollback()
        logger.exception(f"Error bulk creating telemetry: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/telemetry/run/{run_id}", response_model=List[CVDTelemetrySchema])
def get_telemetry_for_run(
    run_id: UUID,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    skip: int = 0,
    limit: int = 10000,
    db: Session = Depends(get_db),
):
    """Get telemetry data for a run"""
    try:
        query = select(CVDTelemetry).where(CVDTelemetry.run_id == run_id)

        if start_time:
            query = query.where(CVDTelemetry.timestamp >= start_time)
        if end_time:
            query = query.where(CVDTelemetry.timestamp <= end_time)

        query = query.order_by(CVDTelemetry.timestamp.asc()).offset(skip).limit(limit)

        result = db.execute(query)
        telemetry = result.scalars().all()

        return telemetry

    except Exception as e:
        logger.exception(f"Error getting telemetry: {e}")
        raise HTTPException(status_code=500, detail=str(e))


_DEFAULT_SIM_RECIPE = {
    "temperature_c": 650.0,
    "pressure_torr": 100.0,
    "gas_flows_sccm": {"SiH4": 50.0, "N2": 1000.0},
    "rf_power_w": 500.0,
    "duration_min": 60.0,
}


def _recipe_params_for_simulator(recipe: Optional["CVDRecipe"]) -> dict:
    """Map a stored CVDRecipe onto the flat parameter dict the HIL simulator's
    ``start_deposition()`` expects.

    Defensive by design: any field absent from the recipe (or no recipe at
    all) falls back to a safe default, so the telemetry stream still starts.
    This replaces the previously fully-hardcoded recipe — the stream now
    reflects the run's real recipe when one exists.
    """
    params = dict(_DEFAULT_SIM_RECIPE)
    if recipe is None:
        return params

    # temperature_profile: {"zones": [{"setpoint_c": 650, ...}, ...]} or a
    # top-level setpoint_c. Use the mean zone setpoint.
    tp = recipe.temperature_profile or {}
    zones = tp.get("zones") if isinstance(tp, dict) else None
    setpoints = (
        [
            z["setpoint_c"]
            for z in zones
            if isinstance(z, dict) and isinstance(z.get("setpoint_c"), (int, float))
        ]
        if isinstance(zones, list)
        else []
    )
    if setpoints:
        params["temperature_c"] = float(sum(setpoints) / len(setpoints))
    elif isinstance(tp, dict) and isinstance(tp.get("setpoint_c"), (int, float)):
        params["temperature_c"] = float(tp["setpoint_c"])

    # pressure_setpoints: a dict — prefer a named key, else the first number.
    ps = recipe.pressure_setpoints or {}
    if isinstance(ps, dict):
        named = next(
            (
                ps[k]
                for k in ("setpoint_torr", "target_torr", "pressure_torr")
                if isinstance(ps.get(k), (int, float))
            ),
            None,
        )
        if named is not None:
            params["pressure_torr"] = float(named)
        else:
            nums = [v for v in ps.values() if isinstance(v, (int, float))]
            if nums:
                params["pressure_torr"] = float(nums[0])

    # gas_flows is already {gas: sccm}.
    if isinstance(recipe.gas_flows, dict) and recipe.gas_flows:
        params["gas_flows_sccm"] = recipe.gas_flows

    # plasma_settings carries RF power for PECVD recipes.
    plasma = recipe.plasma_settings or {}
    if isinstance(plasma, dict):
        rf = next(
            (
                plasma[k]
                for k in ("rf_power_w", "power_w", "rf_power")
                if isinstance(plasma.get(k), (int, float))
            ),
            None,
        )
        if rf is not None:
            params["rf_power_w"] = float(rf)

    return params


def _load_run_recipe(run_id: UUID) -> Optional["CVDRecipe"]:
    """Look up a run's recipe for the (unauthenticated) telemetry websocket.

    The stream isn't user-scoped, so the lookup runs in admin tenancy. Returns
    None — and the caller falls back to the default sim recipe — on any error.
    """
    try:
        from services.shared.tenancy import with_admin_tenancy

        _db = next(get_db())
        try:
            with with_admin_tenancy(_db):
                run_row = _db.query(CVDRun).filter(CVDRun.id == run_id).first()
                if run_row is not None and run_row.cvd_recipe_id is not None:
                    return (
                        _db.query(CVDRecipe).filter(CVDRecipe.id == run_row.cvd_recipe_id).first()
                    )
        finally:
            _db.close()
    except Exception as e:  # pragma: no cover - defensive
        logger.warning(f"Could not load recipe for run {run_id}, using sim defaults: {e}")
    return None


@router.websocket("/ws/telemetry/{run_id}")
async def websocket_telemetry_stream(
    websocket: WebSocket,
    run_id: UUID,
):
    """WebSocket endpoint for real-time telemetry streaming from HIL simulator"""
    await websocket.accept()

    logger.info(f"WebSocket connection established for run {run_id}")

    # Create simulator instance
    simulator = HILCVDSimulator(tool_id="HIL-CVD-SIMULATOR-001", name="HIL CVD Simulator")

    try:
        # Start the simulator with the run's ACTUAL recipe (loaded from the
        # DB), falling back to defaults if the run/recipe can't be found.
        recipe_params = _recipe_params_for_simulator(_load_run_recipe(run_id))
        await simulator.start_deposition(cvd_run_id=run_id, recipe_params=recipe_params)

        logger.info(f"HIL simulator started for run {run_id}")

        # Stream telemetry from simulator
        async for telemetry in simulator.stream_telemetry(run_id, interval_sec=1.0):
            # Convert telemetry object to JSON-serializable dict
            data = {
                "run_id": str(run_id),
                "timestamp": (
                    telemetry.timestamp.isoformat()
                    if telemetry.timestamp
                    else datetime.utcnow().isoformat()
                ),
                "temperatures": telemetry.temperatures or {},
                "pressures": telemetry.pressures or {},
                "gas_flows": telemetry.gas_flows or {},
                "rf_power_w": telemetry.rf_power_w,
                "deposition_rate_nm_min": getattr(telemetry, "deposition_rate_nm_min", None),
                "thickness_nm": getattr(telemetry, "deposited_thickness_nm", None),
            }

            await websocket.send_json(data)

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for run {run_id}")
        # Stop the simulator
        try:
            await simulator.stop_deposition()
        except:
            pass
    except Exception as e:
        logger.exception(f"WebSocket error: {e}")
        try:
            await simulator.stop_deposition()
        except:
            pass
        await websocket.close()


# ============================================================================
# Results
# ============================================================================


@router.post("/results", response_model=CVDResultSchema, status_code=status.HTTP_201_CREATED)
def create_result(
    result: CVDResultCreate,
    db: Session = Depends(get_db),
):
    """Create a CVD result (metrology data)"""
    try:
        db_result = CVDResult(**result.model_dump())
        db.add(db_result)
        db.commit()
        db.refresh(db_result)

        logger.info(f"Created result for run {result.run_id}, wafer {result.wafer_id}")
        return db_result

    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating result: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/results/run/{run_id}", response_model=List[CVDResultSchema])
def get_results_for_run(
    run_id: UUID,
    db: Session = Depends(get_db),
):
    """Get all results for a run"""
    try:
        query = (
            select(CVDResult).where(CVDResult.run_id == run_id).options(joinedload(CVDResult.run))
        )
        result = db.execute(query)
        results = result.scalars().unique().all()

        return results

    except Exception as e:
        logger.exception(f"Error getting results: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# SPC
# ============================================================================


@router.post("/spc/series", response_model=CVDSPCSeriesSchema, status_code=status.HTTP_201_CREATED)
def create_spc_series(
    series: CVDSPCSeriesCreate,
    db: Session = Depends(get_db),
):
    """Create an SPC control chart series"""
    try:
        db_series = CVDSPCSeries(**series.model_dump())
        db.add(db_series)
        db.commit()
        db.refresh(db_series)

        logger.info(f"Created SPC series: {db_series.id} - {db_series.metric_name}")
        return db_series

    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating SPC series: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/spc/series", response_model=List[CVDSPCSeriesSchema])
def list_spc_series(
    org_id: Optional[UUID] = None,
    organization_id: Optional[UUID] = None,  # Alias for org_id
    process_mode_id: Optional[UUID] = None,
    metric_name: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """List SPC series"""
    try:
        query = select(CVDSPCSeries)

        # Use organization_id as fallback if org_id not provided
        effective_org_id = org_id or organization_id

        filters = []
        if effective_org_id:
            filters.append(CVDSPCSeries.org_id == effective_org_id)
        if process_mode_id:
            filters.append(CVDSPCSeries.process_mode_id == process_mode_id)
        if metric_name:
            filters.append(CVDSPCSeries.parameter == metric_name)

        if filters:
            query = query.where(and_(*filters))

        result = db.execute(query)
        series = result.scalars().all()

        return series

    except Exception as e:
        logger.exception(f"Error listing SPC series: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/spc/points", response_model=CVDSPCPointSchema, status_code=status.HTTP_201_CREATED)
def create_spc_point(
    point: CVDSPCPointCreate,
    db: Session = Depends(get_db),
):
    """Add a point to an SPC series"""
    try:
        db_point = CVDSPCPoint(**point.model_dump())
        db.add(db_point)
        db.commit()
        db.refresh(db_point)

        return db_point

    except Exception as e:
        db.rollback()
        logger.exception(f"Error creating SPC point: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/spc/points/{series_id}", response_model=List[CVDSPCPointSchema])
def get_spc_points(
    series_id: UUID,
    limit: int = 1000,
    db: Session = Depends(get_db),
):
    """Get points for an SPC series"""
    try:
        query = (
            select(CVDSPCPoint)
            .where(CVDSPCPoint.series_id == series_id)
            .order_by(CVDSPCPoint.timestamp.desc())
            .limit(limit)
        )

        result = db.execute(query)
        points = result.scalars().all()

        return points

    except Exception as e:
        logger.exception(f"Error getting SPC points: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Analytics
# ============================================================================


@router.post("/analytics", response_model=CVDAnalyticsResponse)
def get_analytics(
    request: CVDAnalyticsRequest,
    db: Session = Depends(get_db),
):
    """Get analytics data for specified metric"""
    try:
        # Build query based on metric
        if request.metric == "thickness":
            base_query = select(
                CVDResult.thickness_nm,
                CVDResult.measurement_timestamp,
                CVDRun.cvd_recipe_id,
                CVDRun.instrument_id,
            )
            base_query = base_query.join(CVDRun, CVDResult.run_id == CVDRun.id)

        else:
            raise HTTPException(status_code=400, detail=f"Unsupported metric: {request.metric}")

        # Apply filters
        filters = [CVDRun.org_id == request.org_id]

        if request.cvd_recipe_id:
            filters.append(CVDRun.cvd_recipe_id == request.cvd_recipe_id)
        if request.instrument_id:
            filters.append(CVDRun.instrument_id == request.instrument_id)

        filters.append(CVDResult.measurement_timestamp >= request.start_date)
        filters.append(CVDResult.measurement_timestamp <= request.end_date)

        base_query = base_query.where(and_(*filters))

        # Execute query
        result = db.execute(base_query)
        rows = result.all()

        # Process data
        values = [row[0] for row in rows if row[0] is not None]

        if not values:
            return CVDAnalyticsResponse(
                metric=request.metric,
                aggregation=request.aggregation,
                data=[],
                summary={"total_count": 0},
            )

        # Calculate summary statistics
        import numpy as np

        summary = {
            "total_count": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

        # Format data (simplified)
        data = [
            {
                "timestamp": row[1].isoformat() if row[1] else None,
                "value": float(row[0]) if row[0] else None,
            }
            for row in rows
            if row[0] is not None
        ]

        return CVDAnalyticsResponse(
            metric=request.metric,
            aggregation=request.aggregation,
            data=data[:1000],  # Limit response size
            summary=summary,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error getting analytics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Health Check
# ============================================================================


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


_ACTIVE_RUN_STATES = (RunStatusModel.RUNNING, RunStatusModel.QUEUED, RunStatusModel.PAUSED)
_TOOL_STATE_FROM_RUN = {
    RunStatusModel.RUNNING: "PROCESSING",
    RunStatusModel.QUEUED: "QUEUED",
    RunStatusModel.PAUSED: "PAUSED",
}


@router.get("/tools/{tool_id}/status")
def get_tool_status(
    tool_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Current state of a CVD tool, derived from its runs in the DB.

    A tool is busy (PROCESSING / QUEUED / PAUSED) when it has a run in one
    of those states; otherwise IDLE. `current_run_id` and progress come from
    the active run; when idle we surface the most recent run for context.
    Replaces the previous hardcoded `state: "IDLE"` placeholder.
    """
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
        "state": "IDLE",
        "current_run_id": None,
        "last_run_id": str(last.id) if last else None,
        "last_run_status": last.status.value if last else None,
    }

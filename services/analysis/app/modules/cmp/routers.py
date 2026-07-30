"""
CMP Module - FastAPI Routers
REST API endpoints for CMP process analytics
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
import logging

from services.shared.db.deps import (
    get_tenant_db,
    get_current_user,
    get_db,
    require_engineer_or_above,
)
from services.shared.db.models import User
from app.modules.cmp import services, schemas

logger = logging.getLogger(__name__)

# All CMP analytics endpoints require an authenticated user (same pattern as
# the sibling PVD router). The dependency lives on the router itself so every
# current and future route is gated by default.
router = APIRouter(
    prefix="/api/cmp",
    tags=["CMP Analytics"],
    dependencies=[Depends(get_current_user)],
)

# Deliberately UN-gated router for the health probe only: the frontend polls
# /api/cmp/health without credentials. Registered separately in app/main.py.
health_router = APIRouter(prefix="/api/cmp", tags=["CMP Analytics"])


# ============================================================================
# Ingestion Endpoints
# ============================================================================


@router.post("/ingest/run-logs", response_model=schemas.IngestionStatsResponse)
async def ingest_run_logs(
    request: schemas.CMPRunLogIngestionRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Ingest CMP run logs from CSV"""
    try:
        stats = services.ingest_run_log_csv(request.file_path, db)
        return schemas.IngestionStatsResponse(**stats)
    except Exception as e:
        logger.error(f"Error ingesting run logs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/metrology-pre", response_model=schemas.IngestionStatsResponse)
async def ingest_metrology_pre(
    request: schemas.CMPMetrologyIngestionRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Ingest pre-CMP metrology data"""
    try:
        stats = services.ingest_metrology_pre_csv(request.file_path, db)
        return schemas.IngestionStatsResponse(**stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/metrology-post", response_model=schemas.IngestionStatsResponse)
async def ingest_metrology_post(
    request: schemas.CMPMetrologyIngestionRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Ingest post-CMP metrology data"""
    try:
        stats = services.ingest_metrology_post_csv(request.file_path, db)
        return schemas.IngestionStatsResponse(**stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/consumables", response_model=schemas.IngestionStatsResponse)
async def ingest_consumables(
    request: schemas.CMPConsumablesIngestionRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Ingest consumables data"""
    try:
        stats = services.ingest_consumables_csv(request.file_path, db)
        return schemas.IngestionStatsResponse(**stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/fdc", response_model=schemas.IngestionStatsResponse)
async def ingest_fdc(
    request: schemas.CMPFdcIngestionRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Ingest FDC trace data"""
    try:
        stats = services.ingest_fdc_csv(request.file_path, db)
        return schemas.IngestionStatsResponse(**stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Run Analytics Endpoints
# ============================================================================


@router.get("/runs", response_model=schemas.CMPRunListResponse)
async def list_runs(
    tool_id: int | None = Query(None),
    status: str | None = Query(None),
    lot_id: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """List CMP runs, newest first (Phase 1.4 — this endpoint simply did not
    exist, which is why the CMP MES page could only show a status panel)."""
    from app.modules.cmp.models import CMPRun

    query = db.query(CMPRun)
    if tool_id is not None:
        query = query.filter(CMPRun.tool_id == tool_id)
    if status:
        query = query.filter(CMPRun.status == status)
    if lot_id:
        query = query.filter(CMPRun.lot_id == lot_id)
    total = query.count()
    rows = query.order_by(CMPRun.start_time.desc()).offset(offset).limit(limit).all()
    return schemas.CMPRunListResponse(
        runs=[
            schemas.CMPRunListItem(
                id=r.id,
                lot_id=r.lot_id,
                tool_id=r.tool_id,
                platen_id=r.platen_id,
                head_id=r.head_id,
                recipe_id=r.recipe_id,
                product_name=r.product_name,
                device_layer=r.device_layer,
                wafer_count=r.wafer_count,
                status=r.status.value if hasattr(r.status, "value") else str(r.status),
                start_time=r.start_time,
                end_time=r.end_time,
                mean_removal_nm=r.mean_removal_nm,
                std_removal_nm=r.std_removal_nm,
            )
            for r in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/runs/{run_id}/summary", response_model=schemas.RunSummaryResponse)
async def get_run_summary(run_id: int, db: Session = Depends(get_tenant_db)):
    """Get comprehensive run summary"""
    try:
        summary = services.get_cmp_run_summary(run_id, db)
        return schemas.RunSummaryResponse(**summary)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting run summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/layers/{layer_type}/dashboard", response_model=schemas.LayerDashboardResponse)
async def get_layer_dashboard(
    layer_type: str, last_n: int = Query(100, ge=1, le=500), db: Session = Depends(get_tenant_db)
):
    """Get dashboard data for a layer"""
    from app.modules.cmp.models import LayerType

    # Validate the enum up front: a bad layer name is caller error (422),
    # not a server fault (this 500'd on e.g. /layers/1/dashboard).
    try:
        LayerType(layer_type)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"layer_type must be one of {[t.value for t in LayerType]}",
        )
    try:
        dashboard = services.get_layer_dashboard(layer_type, db, last_n)
        return schemas.LayerDashboardResponse(**dashboard)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs/{run_id}/anomaly-score", response_model=schemas.AnomalyScoreResponse)
async def get_run_anomaly_score(run_id: int, db: Session = Depends(get_tenant_db)):
    """Get anomaly score for a run"""
    try:
        result = services.predict_anomaly(run_id, db)
        return schemas.AnomalyScoreResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Anomaly model not found. Train model first.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# SPC Endpoints
# ============================================================================


@router.post("/spc/config", response_model=schemas.CMPSPCConfigResponse)
async def create_spc_config(
    config: schemas.CMPSPCConfigCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create or update SPC configuration"""
    try:
        config_params = config.model_dump(
            exclude={"tool_id", "platen_id", "metric_name", "layer_type", "nominal_value"}
        )
        spc_config = services.create_or_update_cmp_spc_config(
            db,
            config.tool_id,
            config.platen_id,
            config.metric_name,
            config.layer_type,
            config_params,
            config.nominal_value,
        )
        return schemas.CMPSPCConfigResponse(
            id=spc_config.id,
            tool_id=spc_config.tool_id,
            platen_id=spc_config.platen_id,
            metric_name=spc_config.metric_name,
            layer_type=spc_config.layer_type.value,
            target_value=spc_config.target_value,
            ucl=spc_config.ucl,
            lcl=spc_config.lcl,
            warning_high=spc_config.warning_high,
            warning_low=spc_config.warning_low,
            window_size=spc_config.window_size,
            ruleset=spc_config.ruleset,
            is_active=spc_config.is_active,
            created_at=spc_config.created_at,
            updated_at=spc_config.updated_at,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/spc/configs", response_model=list[schemas.CMPSPCConfigResponse])
async def list_spc_configs(
    include_inactive: bool = Query(False),
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
):
    """List SPC configurations (Phase 1.4 parity endpoint)."""
    from app.modules.cmp.models import CMPSPCConfig

    query = db.query(CMPSPCConfig)
    if not include_inactive:
        query = query.filter(CMPSPCConfig.is_active.is_(True))
    rows = query.order_by(CMPSPCConfig.id).all()
    return [
        schemas.CMPSPCConfigResponse(
            id=c.id,
            tool_id=c.tool_id,
            platen_id=c.platen_id,
            metric_name=c.metric_name,
            layer_type=c.layer_type.value if hasattr(c.layer_type, "value") else str(c.layer_type),
            target_value=c.target_value,
            ucl=c.ucl,
            lcl=c.lcl,
            warning_high=c.warning_high,
            warning_low=c.warning_low,
            window_size=c.window_size,
            ruleset=c.ruleset,
            is_active=c.is_active,
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in rows
    ]


@router.delete("/spc/config/{config_id}", status_code=204)
async def delete_spc_config(
    config_id: int,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Deactivate an SPC configuration (soft delete — history stays intact
    for audit; charts stop enforcing it immediately). Engineer+ only."""
    from app.modules.cmp.models import CMPSPCConfig

    config = db.query(CMPSPCConfig).filter(CMPSPCConfig.id == config_id).first()
    if not config:
        raise HTTPException(status_code=404, detail="SPC config not found")
    config.is_active = False
    db.commit()


@router.get(
    "/spc/config/{tool_id}/{platen_id}/{layer_type}/{metric_name}",
    response_model=schemas.CMPSPCConfigResponse,
)
async def get_spc_config(
    tool_id: int,
    platen_id: int,
    layer_type: str,
    metric_name: str,
    db: Session = Depends(get_tenant_db),
):
    """Get SPC configuration"""
    config = services.get_cmp_spc_config(db, tool_id, platen_id, metric_name, layer_type)
    if not config:
        raise HTTPException(status_code=404, detail="SPC config not found")
    return schemas.CMPSPCConfigResponse(**config)


@router.get(
    "/spc/{tool_id}/{platen_id}/{layer_type}/{metric_name}", response_model=schemas.SPCChartResponse
)
async def get_spc_chart(
    tool_id: int,
    platen_id: int,
    layer_type: str,
    metric_name: str,
    window: int = Query(50, ge=10, le=200),
    db: Session = Depends(get_tenant_db),
):
    """Get SPC control chart"""
    try:
        spc_data = services.get_spc_chart(metric_name, tool_id, platen_id, layer_type, db, window)
        return schemas.SPCChartResponse(**spc_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Modeling Endpoints
# ============================================================================


@router.post("/models/preston/train", response_model=schemas.CMPPrestonModelResponse)
async def train_preston_model(
    request: schemas.CMPPrestonModelTrainRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Train Preston model"""
    try:
        result = services.train_preston_model(
            request.tool_id, request.platen_id, request.layer_type, db, request.pad_id
        )
        return schemas.CMPPrestonModelResponse(**result, fit_date=result.get("fit_date", None))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/models/response-surface/train", response_model=schemas.CMPResponseSurfaceModelResponse
)
async def train_response_surface(
    request: schemas.CMPResponseSurfaceTrainRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Train response surface model"""
    try:
        result = services.train_response_surface(
            request.doe_plan_id, request.target_metric, db, request.model_type, request.test_size
        )
        return schemas.CMPResponseSurfaceModelResponse(
            **result, train_date=result.get("train_date", None)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/models/anomaly/train", response_model=schemas.AnomalyTrainResponse)
async def train_anomaly_detector(
    request: schemas.AnomalyTrainRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Train anomaly detector"""
    try:
        result = services.train_anomaly_model(db, request.min_samples, request.contamination)
        return schemas.AnomalyTrainResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/models/mrr/predict", response_model=schemas.MRRPredictionResponse)
async def predict_mrr(
    request: schemas.MRRPredictionRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Predict MRR from recipe"""
    try:
        result = services.predict_mrr(request.recipe_id, db)
        return schemas.MRRPredictionResponse(**result, zone_predictions=[])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Optimization Endpoints
# ============================================================================


@router.post("/optimize/recipe", response_model=schemas.CMPRecipeOptimizationResponse)
async def optimize_recipe(
    request: schemas.CMPRecipeOptimizationRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Optimize recipe for target"""
    try:
        result = services.optimize_recipe(
            request.layer_type,
            request.target_removal_nm,
            request.constraints,
            db,
            request.tool_id,
            request.platen_id,
        )
        return schemas.CMPRecipeOptimizationResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/optimize/zone-pressures", response_model=schemas.CMPZoneOptimizationResponse)
async def optimize_zone_pressures(
    request: schemas.CMPZoneOptimizationRequest,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Optimize zone pressures"""
    try:
        result = services.optimize_zones(
            request.recipe_id, db, request.max_iterations, request.target_wiwnu_percent
        )
        return schemas.CMPZoneOptimizationResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# DOE Endpoints
# ============================================================================


@router.post("/doe/plan", response_model=schemas.CMPDoePlanResponse)
async def create_doe_plan(
    request: schemas.CMPDoePlanCreate,
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create DOE plan"""
    try:
        result = services.create_doe_plan(
            request.name, request.layer_type, request.factors, request.design_type, db
        )
        return schemas.CMPDoePlanResponse(
            **result,
            id=result.get("doe_plan_id", 0),
            created_at=None,
            is_active=True,
            n_runs_planned=result.get("n_runs_planned", 0),
            n_runs_executed=0,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Health Check
# ============================================================================


# ============================================================================
# Tool / Recipe CRUD (Phase 6.3)
# ============================================================================
# The MES page's Add Tool / Create Recipe buttons were dead — tools and
# recipes could only enter via CSV ingestion. Org scoping is RLS through
# get_tenant_db (cmp_* policies, migration 0019).


@router.get("/tools", response_model=list[schemas.CMPToolResponse])
async def list_tools(db: Session = Depends(get_tenant_db)):
    from app.modules.cmp.models import CMPTool

    return db.query(CMPTool).order_by(CMPTool.name).all()


@router.post(
    "/tools",
    response_model=schemas.CMPToolResponse,
    status_code=201,
    dependencies=[Depends(require_engineer_or_above)],
)
async def create_tool(
    payload: schemas.CMPToolCreate,
    db: Session = Depends(get_tenant_db),
    user: User = Depends(get_current_user),
):
    """Register a CMP tool with a default bulk platen and multi-zone head so
    Create Recipe works immediately."""
    from app.modules.cmp.models import (
        CarrierType,
        CMPHead,
        CMPPlaten,
        CMPTool,
        PlatenRole,
        ToolType,
    )

    if db.query(CMPTool).filter(CMPTool.name == payload.name).first():
        raise HTTPException(status_code=409, detail=f"Tool '{payload.name}' already exists")
    try:
        tool_type = ToolType(payload.tool_type)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"tool_type must be one of {[t.value for t in ToolType]}",
        )
    tool = CMPTool(
        **{**payload.model_dump(), "tool_type": tool_type},
        organization_id=user.organization_id,
    )
    db.add(tool)
    # flush+refresh BEFORE commit — refresh-after-commit can land on a pool
    # connection whose tenancy GUC was reset by a concurrent request; RLS
    # then hides the new row (see the PVD router's create_tool).
    db.flush()
    db.refresh(tool)
    db.add(
        CMPPlaten(
            tool_id=tool.id,
            name="P1",
            platen_role=PlatenRole.BULK,
            organization_id=user.organization_id,
        )
    )
    db.add(
        CMPHead(
            tool_id=tool.id,
            name="H1",
            carrier_type=CarrierType.MULTI_ZONE,
            wafer_diameter_mm=300.0,
            organization_id=user.organization_id,
        )
    )
    db.commit()
    return tool


@router.get("/tools/{tool_id}/platens", response_model=list[schemas.CMPPlatenResponse])
async def list_platens(tool_id: int, db: Session = Depends(get_tenant_db)):
    from app.modules.cmp.models import CMPPlaten

    return db.query(CMPPlaten).filter(CMPPlaten.tool_id == tool_id).order_by(CMPPlaten.name).all()


@router.get("/tools/{tool_id}/heads", response_model=list[schemas.CMPHeadResponse])
async def list_heads(tool_id: int, db: Session = Depends(get_tenant_db)):
    from app.modules.cmp.models import CMPHead

    return db.query(CMPHead).filter(CMPHead.tool_id == tool_id).order_by(CMPHead.name).all()


@router.get("/recipes", response_model=list[schemas.CMPRecipeResponse])
async def list_recipes(db: Session = Depends(get_tenant_db)):
    from app.modules.cmp.models import CMPRecipe

    return db.query(CMPRecipe).order_by(CMPRecipe.name).all()


@router.post(
    "/recipes",
    response_model=schemas.CMPRecipeResponse,
    status_code=201,
    dependencies=[Depends(require_engineer_or_above)],
)
async def create_recipe(
    payload: schemas.CMPRecipeCreate,
    db: Session = Depends(get_tenant_db),
    user: User = Depends(get_current_user),
):
    from app.modules.cmp.models import CMPHead, CMPPlaten, CMPRecipe, CMPTool, LayerType

    for model, value, label in (
        (CMPTool, payload.tool_id, "Tool"),
        (CMPPlaten, payload.platen_id, "Platen"),
        (CMPHead, payload.head_id, "Head"),
    ):
        if db.get(model, value) is None:
            raise HTTPException(status_code=404, detail=f"{label} {value} not found")
    try:
        layer = LayerType(payload.layer_type)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"layer_type must be one of {[t.value for t in LayerType]}",
        )
    recipe = CMPRecipe(
        **{**payload.model_dump(), "layer_type": layer},
        organization_id=user.organization_id,
    )
    db.add(recipe)
    db.flush()
    db.refresh(recipe)  # within the txn — see create_tool
    db.commit()
    return recipe


@router.post(
    "/runs",
    response_model=schemas.CMPRunCreateResponse,
    status_code=201,
    dependencies=[Depends(require_engineer_or_above)],
)
async def create_run(
    payload: schemas.CMPRunCreate,
    db: Session = Depends(get_tenant_db),
    user: User = Depends(get_current_user),
):
    """Manual run entry — the MES New Run action. Bulk history still comes
    through /ingest/run-logs."""
    from app.modules.cmp.models import CMPHead, CMPPlaten, CMPRecipe, CMPRun, CMPTool, RunStatus

    for model, value, label in (
        (CMPTool, payload.tool_id, "Tool"),
        (CMPPlaten, payload.platen_id, "Platen"),
        (CMPHead, payload.head_id, "Head"),
    ):
        if db.get(model, value) is None:
            raise HTTPException(status_code=404, detail=f"{label} {value} not found")
    if payload.recipe_id is not None and db.get(CMPRecipe, payload.recipe_id) is None:
        raise HTTPException(status_code=404, detail=f"Recipe {payload.recipe_id} not found")
    try:
        status = RunStatus(payload.status)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"status must be one of {[t.value for t in RunStatus]}",
        )
    run = CMPRun(
        **{**payload.model_dump(), "status": status},
        organization_id=user.organization_id,
    )
    db.add(run)
    db.flush()
    db.refresh(run)  # within the txn — see create_tool
    db.commit()
    return run


@health_router.get("/health")
async def health_check():
    """Health check (public — polled unauthenticated by the frontend)"""
    return {"status": "healthy", "module": "cmp"}

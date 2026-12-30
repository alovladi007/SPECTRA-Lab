"""
PVD Module - FastAPI Routers
REST API endpoints for PVD process analytics
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from sqlalchemy import text
from sqlalchemy.orm import Session
import tempfile
import os
import logging

from services.shared.db.deps import get_tenant_db, get_db
from app.modules.pvd.models import (
    ChamberType,
    PVDChamber,
    PVDRecipe,
    PVDRun,
    PVDTool,
)
from app.modules.pvd.schemas import (
    PVDChamberCreate,
    PVDChamberResponse,
    PVDRecipeCreate,
    PVDRecipeResponse,
    PVDRunCreate,
    PVDRunResponse,
    PVDToolCreate,
    PVDToolResponse,
    RunAnalyticsResponse,
    RunListItem,
    SPCChartResponse,
    SPCConfigCreate,
    SPCConfigResponse,
    IngestionStatsResponse,
    FaultClassifierTrainingResponse,
    FaultLikelihoodResponse,
)
from app.modules.pvd.services import (
    create_or_update_spc_config,
    get_spc_config,
    list_spc_configs,
    deactivate_spc_config,
    get_run_analytics,
    get_recent_runs,
    get_chamber_recent_spc,
    get_multi_metric_spc,
    train_fault_classifier,
    predict_run_fault_likelihood,
    ingest_run_log_csv,
    ingest_measurements_csv,
)
from services.shared.db.deps import get_current_user, require_engineer_or_above

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/pvd", tags=["PVD Analytics"])


# ============================================================================
# Data Ingestion Endpoints
# ============================================================================


@router.post(
    "/ingest/run-log",
    response_model=IngestionStatsResponse,
    summary="Ingest PVD run log from CSV",
    dependencies=[Depends(require_engineer_or_above)],
)
async def ingest_run_log(
    file: UploadFile = File(..., description="CSV file with PVD run logs"),
    db: Session = Depends(get_tenant_db),
):
    """
    Ingest PVD run logs from CSV file upload.

    **CSV Schema:**
    - tool_name: str
    - chamber_name: str
    - recipe_name: str
    - lot_id: str
    - wafer_count: int
    - product_name: str (optional)
    - device_layer: str (optional)
    - start_time: datetime str
    - end_time: datetime str
    - operator_id: str
    - status: str (completed, aborted, hold)
    - notes: str (optional)
    - steps_json: JSON string with step data

    **Returns:**
    - Statistics about ingestion (tools created, runs created, etc.)

    **Example:**
    ```bash
    curl -X POST "http://localhost:8000/api/pvd/ingest/run-log" \\
         -H "Authorization: Bearer <token>" \\
         -F "file=@run_log.csv"
    ```
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="File must be a CSV")

    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="wb") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Ingest the CSV
        stats = ingest_run_log_csv(db, tmp_path)
        logger.info(f"Ingested run log: {stats}")
        return IngestionStatsResponse(**stats)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="CSV file not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error ingesting run log: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.post(
    "/ingest/measurements",
    response_model=IngestionStatsResponse,
    summary="Ingest PVD film measurements from CSV",
    dependencies=[Depends(require_engineer_or_above)],
)
async def ingest_measurements(
    file: UploadFile = File(..., description="CSV file with PVD measurements"),
    db: Session = Depends(get_tenant_db),
):
    """
    Ingest PVD film measurements from CSV file upload.

    **CSV Schema:**
    - lot_id: str
    - tool_name: str
    - chamber_name: str
    - recipe_name: str
    - run_start_time: datetime str
    - wafer_id: str
    - site_id: str
    - radius_mm: float (optional)
    - theta_deg: float (optional)
    - thickness_nm: float (optional)
    - sheet_res_ohm_per_sq: float (optional)
    - stress_mpa: float (optional)
    - defect_density_per_cm2: float (optional)
    - adhesion_result: str (pass/fail/not_tested)
    - adhesion_value_n_per_cm: float (optional)
    - measurement_tool: str (optional)
    - measurement_time: datetime str (optional)

    **Returns:**
    - Statistics about ingestion (measurements created, runs matched)

    **Example:**
    ```bash
    curl -X POST "http://localhost:8000/api/pvd/ingest/measurements" \\
         -H "Authorization: Bearer <token>" \\
         -F "file=@measurements.csv"
    ```
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="File must be a CSV")

    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="wb") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Ingest the CSV
        stats = ingest_measurements_csv(db, tmp_path)
        logger.info(f"Ingested measurements: {stats}")
        return IngestionStatsResponse(**stats)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="CSV file not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error ingesting measurements: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================================
# Run Analytics Endpoints
# ============================================================================


@router.get(
    "/runs/{run_id}/analytics",
    response_model=RunAnalyticsResponse,
    summary="Get comprehensive analytics for a PVD run",
    dependencies=[Depends(get_current_user)],
)
async def get_run_analytics_endpoint(
    run_id: int,
    include_thickness: bool = Query(True, description="Include thickness summary"),
    include_sheet_res: bool = Query(True, description="Include sheet resistance summary"),
    include_stress: bool = Query(True, description="Include stress summary"),
    include_adhesion: bool = Query(True, description="Include adhesion summary"),
    include_deposition_rate: bool = Query(True, description="Include deposition rate"),
    include_fault_likelihood: bool = Query(True, description="Include fault prediction"),
    db: Session = Depends(get_tenant_db),
):
    """
    Get comprehensive analytics for a specific PVD run.

    **Returns:**
    - Thickness summary (mean, std, min, max, uniformity)
    - Sheet resistance summary
    - Stress summary (mean, std, classification)
    - Adhesion test summary (pass rate, failure rate)
    - Deposition rate estimation
    - ML-based fault likelihood prediction

    **Example:**
    ```bash
    curl -X GET "http://localhost:8000/api/pvd/runs/123/analytics" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    try:
        analytics = get_run_analytics(
            session=db,
            run_id=run_id,
            include_thickness=include_thickness,
            include_sheet_res=include_sheet_res,
            include_stress=include_stress,
            include_adhesion=include_adhesion,
            include_deposition_rate=include_deposition_rate,
            include_fault_likelihood=include_fault_likelihood,
        )
        return RunAnalyticsResponse(**analytics)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting analytics for run {run_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Analytics computation failed: {str(e)}")


@router.get(
    "/runs",
    response_model=List[RunListItem],
    summary="List recent PVD runs",
    dependencies=[Depends(get_current_user)],
)
async def list_runs(
    tool_id: Optional[int] = Query(None, description="Filter by tool ID"),
    chamber_id: Optional[int] = Query(None, description="Filter by chamber ID"),
    recipe_id: Optional[int] = Query(None, description="Filter by recipe ID"),
    limit: int = Query(50, ge=1, le=500, description="Maximum number of runs to return"),
    db: Session = Depends(get_tenant_db),
):
    """
    List recent PVD runs with optional filtering.

    **Query Parameters:**
    - tool_id: Filter by specific tool
    - chamber_id: Filter by specific chamber
    - recipe_id: Filter by specific recipe
    - limit: Maximum number of runs (1-500)

    **Returns:**
    - List of runs with basic information

    **Example:**
    ```bash
    curl -X GET "http://localhost:8000/api/pvd/runs?tool_id=1&limit=100" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    try:
        runs = get_recent_runs(
            session=db, tool_id=tool_id, chamber_id=chamber_id, recipe_id=recipe_id, limit=limit
        )
        return [RunListItem(**run) for run in runs]
    except Exception as e:
        logger.error(f"Error listing runs: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list runs: {str(e)}")


# ============================================================================
# SPC Endpoints
# ============================================================================


@router.get(
    "/spc/{tool_id}/{chamber_id}/{metric_name}",
    response_model=SPCChartResponse,
    summary="Get SPC chart for a specific metric",
    dependencies=[Depends(get_current_user)],
)
async def get_spc_chart(
    tool_id: int,
    chamber_id: int,
    metric_name: str,
    window_size: int = Query(50, ge=10, le=200, description="Number of recent runs"),
    use_stored_config: bool = Query(True, description="Use stored SPC config if available"),
    db: Session = Depends(get_tenant_db),
):
    """
    Get SPC control chart for a specific tool/chamber/metric combination.

    **Path Parameters:**
    - tool_id: PVD tool ID
    - chamber_id: PVD chamber ID
    - metric_name: Metric name (e.g., "thickness_nm", "uniformity_percent", "stress_mpa")

    **Query Parameters:**
    - window_size: Number of recent runs to include (10-200)
    - use_stored_config: Whether to use stored SPC config or defaults

    **Returns:**
    - SPC chart data with values, limits, violations, and Cpk

    **Example:**
    ```bash
    curl -X GET "http://localhost:8000/api/pvd/spc/1/2/thickness_nm?window_size=100" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    try:
        spc_data = get_chamber_recent_spc(
            session=db,
            tool_id=tool_id,
            chamber_id=chamber_id,
            metric_name=metric_name,
            window_size=window_size,
            use_stored_config=use_stored_config,
        )
        return SPCChartResponse(**spc_data)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting SPC chart: {e}")
        raise HTTPException(status_code=500, detail=f"SPC computation failed: {str(e)}")


@router.get(
    "/spc/{tool_id}/{chamber_id}/multi",
    summary="Get SPC charts for multiple metrics",
    dependencies=[Depends(get_current_user)],
)
async def get_multi_metric_spc_endpoint(
    tool_id: int,
    chamber_id: int,
    metrics: List[str] = Query(..., description="List of metric names"),
    window_size: int = Query(50, ge=10, le=200),
    db: Session = Depends(get_tenant_db),
):
    """
    Get SPC charts for multiple metrics at once.

    **Example:**
    ```bash
    curl -X GET "http://localhost:8000/api/pvd/spc/1/2/multi?metrics=thickness_nm&metrics=uniformity_percent" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    try:
        spc_data = get_multi_metric_spc(
            session=db,
            tool_id=tool_id,
            chamber_id=chamber_id,
            metric_names=metrics,
            window_size=window_size,
        )
        return spc_data
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting multi-metric SPC: {e}")
        raise HTTPException(status_code=500, detail=f"SPC computation failed: {str(e)}")


# ============================================================================
# SPC Configuration Endpoints
# ============================================================================


@router.post(
    "/spc/config",
    response_model=SPCConfigResponse,
    summary="Create or update SPC configuration",
    dependencies=[Depends(require_engineer_or_above)],
)
async def create_spc_config(config: SPCConfigCreate, db: Session = Depends(get_tenant_db)):
    """
    Create or update SPC configuration for a tool/chamber/metric.

    **Request Body:**
    - tool_id: PVD tool ID
    - chamber_id: PVD chamber ID
    - metric_name: Metric name
    - target_value: Target value (optional)
    - ucl: Upper control limit (optional)
    - lcl: Lower control limit (optional)
    - warning_high: Upper warning limit (optional)
    - warning_low: Lower warning limit (optional)
    - window_size: SPC window size
    - ruleset: SPC ruleset name
    - nominal_value: Nominal value for percentage-based calculations (optional)

    **Example:**
    ```bash
    curl -X POST "http://localhost:8000/api/pvd/spc/config" \\
         -H "Authorization: Bearer <token>" \\
         -H "Content-Type: application/json" \\
         -d '{
           "tool_id": 1,
           "chamber_id": 2,
           "metric_name": "thickness_nm",
           "nominal_value": 100.0,
           "window_size": 50,
           "ruleset": "western_electric_basic"
         }'
    ```
    """
    try:
        config_params = config.model_dump(
            exclude={"tool_id", "chamber_id", "metric_name", "nominal_value"}
        )

        spc_config = create_or_update_spc_config(
            session=db,
            tool_id=config.tool_id,
            chamber_id=config.chamber_id,
            metric_name=config.metric_name,
            config_params=config_params,
            nominal_value=config.nominal_value,
        )

        return SPCConfigResponse(
            id=spc_config.id,
            tool_id=spc_config.tool_id,
            chamber_id=spc_config.chamber_id,
            metric_name=spc_config.metric_name,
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
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error creating SPC config: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create SPC config: {str(e)}")


@router.get(
    "/spc/config/{tool_id}/{chamber_id}/{metric_name}",
    response_model=SPCConfigResponse,
    summary="Get SPC configuration",
    dependencies=[Depends(get_current_user)],
)
async def get_spc_config_endpoint(
    tool_id: int, chamber_id: int, metric_name: str, db: Session = Depends(get_tenant_db)
):
    """
    Get SPC configuration for a specific tool/chamber/metric.

    **Example:**
    ```bash
    curl -X GET "http://localhost:8000/api/pvd/spc/config/1/2/thickness_nm" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    config_data = get_spc_config(db, tool_id, chamber_id, metric_name)

    if not config_data:
        raise HTTPException(
            status_code=404,
            detail=f"No SPC config found for {metric_name} on tool {tool_id}, chamber {chamber_id}",
        )

    return SPCConfigResponse(**config_data)


@router.get(
    "/spc/configs",
    response_model=List[SPCConfigResponse],
    summary="List SPC configurations",
    dependencies=[Depends(get_current_user)],
)
async def list_spc_configs_endpoint(
    tool_id: Optional[int] = Query(None),
    chamber_id: Optional[int] = Query(None),
    metric_name: Optional[str] = Query(None),
    active_only: bool = Query(True),
    db: Session = Depends(get_tenant_db),
):
    """
    List SPC configurations with optional filtering.

    **Example:**
    ```bash
    curl -X GET "http://localhost:8000/api/pvd/spc/configs?tool_id=1" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    try:
        configs = list_spc_configs(
            session=db,
            tool_id=tool_id,
            chamber_id=chamber_id,
            metric_name=metric_name,
            active_only=active_only,
        )
        return [SPCConfigResponse(**cfg) for cfg in configs]
    except Exception as e:
        logger.error(f"Error listing SPC configs: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list SPC configs: {str(e)}")


@router.delete(
    "/spc/config/{tool_id}/{chamber_id}/{metric_name}",
    summary="Deactivate SPC configuration",
    dependencies=[Depends(require_engineer_or_above)],
)
async def deactivate_spc_config_endpoint(
    tool_id: int, chamber_id: int, metric_name: str, db: Session = Depends(get_tenant_db)
):
    """
    Deactivate (soft delete) an SPC configuration.

    **Example:**
    ```bash
    curl -X DELETE "http://localhost:8000/api/pvd/spc/config/1/2/thickness_nm" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    success = deactivate_spc_config(db, tool_id, chamber_id, metric_name)

    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"No SPC config found for {metric_name} on tool {tool_id}, chamber {chamber_id}",
        )

    return {"message": "SPC config deactivated successfully"}


# ============================================================================
# Machine Learning Endpoints
# ============================================================================


@router.post(
    "/ml/train",
    response_model=FaultClassifierTrainingResponse,
    summary="Train fault classifier model",
    dependencies=[Depends(require_engineer_or_above)],
)
async def train_fault_classifier_endpoint(
    min_samples: int = Query(30, ge=10, description="Minimum samples required"),
    db: Session = Depends(get_tenant_db),
):
    """
    Train ML fault classifier on all available PVD run data.

    **Query Parameters:**
    - min_samples: Minimum number of samples required for training (default: 30)

    **Returns:**
    - Training results with accuracy, precision, recall, F1 score
    - Feature importance rankings
    - Confusion matrix

    **Example:**
    ```bash
    curl -X POST "http://localhost:8000/api/pvd/ml/train?min_samples=50" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    try:
        training_results = train_fault_classifier(db, min_samples)
        return FaultClassifierTrainingResponse(**training_results)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error training fault classifier: {e}")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


@router.get(
    "/runs/{run_id}/fault-likelihood",
    response_model=FaultLikelihoodResponse,
    summary="Predict fault likelihood for a run",
    dependencies=[Depends(get_current_user)],
)
async def predict_fault_endpoint(run_id: int, db: Session = Depends(get_tenant_db)):
    """
    Predict fault likelihood for a specific PVD run using trained ML model.

    **Returns:**
    - Fault probability (0.0 to 1.0)
    - Binary fault prediction
    - Model path used

    **Example:**
    ```bash
    curl -X GET "http://localhost:8000/api/pvd/runs/123/fault-likelihood" \\
         -H "Authorization: Bearer <token>"
    ```
    """
    try:
        prediction = predict_run_fault_likelihood(db, run_id)
        return FaultLikelihoodResponse(**prediction)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error predicting fault for run {run_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ============================================================================
# Tool / Recipe / Run CRUD (Phase 6.3)
# ============================================================================
# The MES page's Add Tool / Create Recipe / New Run buttons were dead: the
# Create schemas existed but no routes were ever authored — runs could only
# enter via CSV ingestion. Org scoping is RLS through get_tenant_db
# (pvd_* policies, migration 0019); organization_id is stamped by the
# GUC-derived column default.


@router.get(
    "/tools",
    response_model=List[PVDToolResponse],
    summary="List PVD tools",
    dependencies=[Depends(get_current_user)],
)
async def list_tools(db: Session = Depends(get_tenant_db)):
    return db.query(PVDTool).order_by(PVDTool.name).all()


@router.post(
    "/tools",
    response_model=PVDToolResponse,
    status_code=201,
    summary="Register a PVD tool (with a default chamber)",
    dependencies=[Depends(require_engineer_or_above)],
)
async def create_tool(
    payload: PVDToolCreate,
    db: Session = Depends(get_tenant_db),
    user=Depends(get_current_user),
):
    if db.query(PVDTool).filter(PVDTool.name == payload.name).first():
        raise HTTPException(status_code=409, detail=f"Tool '{payload.name}' already exists")
    # organization_id stamped explicitly: the ORM includes the column in the
    # INSERT (as NULL) which overrides the GUC-derived column DEFAULT and
    # would trip the RLS WITH CHECK.
    tool = PVDTool(**payload.model_dump(), organization_id=user.organization_id)
    db.add(tool)
    # flush+refresh BEFORE commit: refresh-after-commit re-acquires a pool
    # connection whose tenancy GUC may have been reset by a concurrent
    # request's teardown — RLS then hides the just-committed row and the
    # refresh raises. Inside the transaction the row is always visible;
    # expire_on_commit=False keeps the loaded attrs for the response.
    db.flush()
    db.refresh(tool)
    # Recipes require a chamber; give every new tool one so Create Recipe
    # works immediately. More chambers via POST /chambers.
    db.add(
        PVDChamber(
            tool_id=tool.id,
            name="Chamber A",
            chamber_type=ChamberType.METAL_SPUTTER,
            organization_id=user.organization_id,
        )
    )
    db.commit()
    return tool


@router.get(
    "/chambers",
    response_model=List[PVDChamberResponse],
    summary="List PVD chambers",
    dependencies=[Depends(get_current_user)],
)
async def list_chambers(tool_id: Optional[int] = Query(None), db: Session = Depends(get_tenant_db)):
    q = db.query(PVDChamber)
    if tool_id is not None:
        q = q.filter(PVDChamber.tool_id == tool_id)
    return q.order_by(PVDChamber.tool_id, PVDChamber.name).all()


@router.post(
    "/chambers",
    response_model=PVDChamberResponse,
    status_code=201,
    summary="Add a chamber to a tool",
    dependencies=[Depends(require_engineer_or_above)],
)
async def create_chamber(
    payload: PVDChamberCreate,
    db: Session = Depends(get_tenant_db),
    user=Depends(get_current_user),
):
    if db.get(PVDTool, payload.tool_id) is None:
        raise HTTPException(status_code=404, detail=f"Tool {payload.tool_id} not found")
    chamber = PVDChamber(**payload.model_dump(), organization_id=user.organization_id)
    db.add(chamber)
    db.flush()
    db.refresh(chamber)  # within the txn — see create_tool
    db.commit()
    return chamber


@router.get(
    "/recipes",
    response_model=List[PVDRecipeResponse],
    summary="List PVD recipes",
    dependencies=[Depends(get_current_user)],
)
async def list_recipes(db: Session = Depends(get_tenant_db)):
    return db.query(PVDRecipe).order_by(PVDRecipe.name).all()


@router.post(
    "/recipes",
    response_model=PVDRecipeResponse,
    status_code=201,
    summary="Create a PVD recipe",
    dependencies=[Depends(require_engineer_or_above)],
)
async def create_recipe(
    payload: PVDRecipeCreate,
    db: Session = Depends(get_tenant_db),
    user=Depends(get_current_user),
):
    if db.get(PVDChamber, payload.chamber_id) is None:
        raise HTTPException(status_code=404, detail=f"Chamber {payload.chamber_id} not found")
    recipe = PVDRecipe(**payload.model_dump(), organization_id=user.organization_id)
    db.add(recipe)
    db.flush()
    db.refresh(recipe)  # within the txn — see create_tool
    db.commit()
    return recipe


@router.post(
    "/runs",
    response_model=PVDRunResponse,
    status_code=201,
    summary="Log a PVD run manually",
    dependencies=[Depends(require_engineer_or_above)],
)
async def create_run(
    payload: PVDRunCreate,
    db: Session = Depends(get_tenant_db),
    user=Depends(get_current_user),
):
    """Manual run entry — the MES New Run action. Bulk history still comes
    through /ingest/run-log; this records a single run against an existing
    tool/chamber/recipe."""
    for model, value, label in (
        (PVDTool, payload.tool_id, "Tool"),
        (PVDChamber, payload.chamber_id, "Chamber"),
        (PVDRecipe, payload.recipe_id, "Recipe"),
    ):
        if db.get(model, value) is None:
            raise HTTPException(status_code=404, detail=f"{label} {value} not found")
    run = PVDRun(**payload.model_dump(), organization_id=user.organization_id)
    db.add(run)
    db.flush()
    db.refresh(run)  # within the txn — see create_tool
    db.commit()
    return run


# ============================================================================
# Health Check
# ============================================================================


@router.get("/health", summary="PVD module health check")
async def health_check(db: Session = Depends(get_tenant_db)):
    """
    Health check endpoint for PVD module.

    **Returns:**
    - Module status
    - Database connection status
    """
    try:
        # Test database connection
        db.execute(text("SELECT 1"))
        return {"status": "healthy", "module": "pvd", "database": "connected"}
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "module": "pvd", "database": "disconnected", "error": str(e)}

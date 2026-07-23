"""
CMP Module - Pydantic Schemas
API request/response models for CMP process analytics
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict

# ============================================================================
# Tool / Recipe CRUD Schemas (Phase 6.3)
# ============================================================================


class CMPToolCreate(BaseModel):
    name: str = Field(..., max_length=100)
    oem: str = Field(..., max_length=100)
    model: str = Field(..., max_length=100)
    location: Optional[str] = Field(None, max_length=100)
    tool_type: str = Field("polisher", description="polisher | cleaner | polisher_cleaner_cluster")
    notes: Optional[str] = None


class CMPToolResponse(CMPToolCreate):
    id: int
    is_active: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CMPPlatenResponse(BaseModel):
    id: int
    tool_id: int
    name: str
    platen_role: str
    is_active: bool

    model_config = ConfigDict(from_attributes=True)


class CMPHeadResponse(BaseModel):
    id: int
    tool_id: int
    name: str
    carrier_type: str
    wafer_diameter_mm: float
    is_active: bool

    model_config = ConfigDict(from_attributes=True)


class CMPRecipeCreate(BaseModel):
    tool_id: int
    platen_id: int
    head_id: int
    name: str = Field(..., max_length=200)
    layer_type: str = Field(..., description="oxide | tungsten | copper | ... (LayerType)")
    description: Optional[str] = None
    total_polish_time_s: float = Field(..., gt=0)
    target_removal_nm: Optional[float] = Field(None, gt=0)
    version: Optional[str] = Field(None, max_length=50)


class CMPRunCreate(BaseModel):
    tool_id: int
    platen_id: int
    head_id: int
    recipe_id: Optional[int] = None
    lot_id: str = Field(..., max_length=100)
    wafer_count: int = Field(..., gt=0)
    product_name: Optional[str] = Field(None, max_length=200)
    device_layer: Optional[str] = Field(None, max_length=100)
    start_time: datetime
    end_time: Optional[datetime] = None
    operator_id: Optional[str] = Field(None, max_length=100)
    status: str = Field("completed", description="completed | aborted | hold | in_progress")
    notes: Optional[str] = None


class CMPRunCreateResponse(CMPRunCreate):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CMPRecipeResponse(CMPRecipeCreate):
    id: int
    is_active: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Ingestion Schemas
# ============================================================================


class CMPIngestionRequest(BaseModel):
    """Base ingestion request"""

    file_path: str = Field(..., description="Path to CSV file for ingestion")

    model_config = ConfigDict(from_attributes=True)


class CMPRunLogIngestionRequest(CMPIngestionRequest):
    """Request for run log ingestion"""

    pass


class CMPMetrologyIngestionRequest(CMPIngestionRequest):
    """Request for metrology data ingestion"""

    pre_cmp: bool = Field(True, description="True for pre-CMP, False for post-CMP")


class CMPConsumablesIngestionRequest(CMPIngestionRequest):
    """Request for consumables ingestion"""

    pass


class CMPFdcIngestionRequest(CMPIngestionRequest):
    """Request for FDC trace ingestion"""

    pass


class IngestionStatsResponse(BaseModel):
    """Response with ingestion statistics"""

    tools_created: int = 0
    tools_existing: int = 0
    platens_created: int = 0
    heads_created: int = 0
    zones_created: int = 0
    slurries_created: int = 0
    pads_created: int = 0
    conditioners_created: int = 0
    recipes_created: int = 0
    runs_created: int = 0
    wafers_created: int = 0
    site_measurements_created: int = 0
    fdc_traces_created: int = 0
    total_processed: int = 0

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Run & Analytics Schemas
# ============================================================================


class WaferMetrics(BaseModel):
    """Per-wafer metrics"""

    wafer_id: str
    removal_nm: Optional[float] = None
    wiwnu_percent: Optional[float] = None
    dishing_nm: Optional[float] = None
    erosion_nm: Optional[float] = None
    scratch_count: Optional[int] = 0
    particle_count_per_cm2: Optional[float] = 0.0
    defect_bin: Optional[str] = "unknown"

    model_config = ConfigDict(from_attributes=True)


class RunMetricsSummary(BaseModel):
    """Summary metrics for a run"""

    mean_removal_nm: Optional[float] = None
    std_removal_nm: Optional[float] = None
    min_removal_nm: Optional[float] = None
    max_removal_nm: Optional[float] = None
    mean_wiwnu_percent: Optional[float] = None
    mean_dishing_nm: Optional[float] = None
    mean_erosion_nm: Optional[float] = None
    total_defect_count: Optional[int] = 0
    wafer_count: int = 0

    model_config = ConfigDict(from_attributes=True)


class RunSummaryResponse(BaseModel):
    """Comprehensive run summary"""

    run_id: int
    tool_name: Optional[str] = None
    platen_name: Optional[str] = None
    head_name: Optional[str] = None
    recipe_name: Optional[str] = None
    layer_type: Optional[str] = None
    lot_id: str
    product_name: Optional[str] = None
    wafer_count: int
    start_time: datetime
    end_time: Optional[datetime] = None
    status: str
    operator_id: Optional[str] = None

    # Metrics
    metrics: Optional[RunMetricsSummary] = None
    wafer_details: List[WaferMetrics] = []

    # SPC status
    spc_violations: List[str] = []
    spc_status: str = "unknown"  # "in_control", "warning", "out_of_control"

    # Anomaly score
    anomaly_score: Optional[float] = None
    anomaly_probability: Optional[float] = None

    # Consumables
    pad_name: Optional[str] = None
    slurry_name: Optional[str] = None
    conditioner_name: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class LayerDashboardResponse(BaseModel):
    """Dashboard data for a specific layer type"""

    layer_type: str
    last_n_runs: int

    # Aggregate stats
    mean_removal_nm: Optional[float] = None
    std_removal_nm: Optional[float] = None
    mean_wiwnu_percent: Optional[float] = None
    std_wiwnu_percent: Optional[float] = None
    mean_dishing_nm: Optional[float] = None
    mean_erosion_nm: Optional[float] = None

    # Tool/platen breakdown
    tool_platen_stats: List[Dict[str, Any]] = []

    # Consumable aging trends
    pad_age_trends: List[Dict[str, Any]] = []
    slurry_age_trends: List[Dict[str, Any]] = []

    # SPC status counts
    spc_in_control: int = 0
    spc_warning: int = 0
    spc_out_of_control: int = 0

    # Recent runs
    recent_run_ids: List[int] = []

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# SPC Schemas
# ============================================================================


class CMPSPCConfigCreate(BaseModel):
    """Create SPC configuration"""

    tool_id: int
    platen_id: int
    metric_name: str
    layer_type: str

    target_value: Optional[float] = None
    ucl: Optional[float] = None
    lcl: Optional[float] = None
    warning_high: Optional[float] = None
    warning_low: Optional[float] = None
    window_size: int = 50
    ruleset: str = "western_electric_basic"

    nominal_value: Optional[float] = None  # For percentage-based calculation

    model_config = ConfigDict(from_attributes=True)


class CMPSPCConfigResponse(BaseModel):
    """SPC configuration response"""

    id: int
    tool_id: int
    platen_id: int
    metric_name: str
    layer_type: str
    target_value: Optional[float] = None
    ucl: Optional[float] = None
    lcl: Optional[float] = None
    warning_high: Optional[float] = None
    warning_low: Optional[float] = None
    window_size: int
    ruleset: str
    is_active: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class SPCViolation(BaseModel):
    """SPC rule violation"""

    index: int
    rule_name: str
    severity: str  # "warning" or "violation"
    value: float

    model_config = ConfigDict(from_attributes=True)


class SPCChartResponse(BaseModel):
    """SPC control chart data"""

    metric_name: str
    tool_id: int
    platen_id: int
    layer_type: str
    run_ids: List[int] = []
    timestamps: List[datetime] = []
    values: List[float] = []
    target: Optional[float] = None
    ucl: Optional[float] = None
    lcl: Optional[float] = None
    warning_high: Optional[float] = None
    warning_low: Optional[float] = None
    violations: List[SPCViolation] = []
    cpk: Optional[float] = None
    window_size: int

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# DOE Schemas
# ============================================================================


class CMPDoePlanCreate(BaseModel):
    """Create DOE plan"""

    name: str
    layer_type: str
    design_type: str = "full_factorial"
    factors: Dict[str, List[float]] = Field(
        ..., description="Factor names and levels, e.g., {'pressure_psi': [2, 3, 4]}"
    )
    description: Optional[str] = None
    created_by: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class CMPDoePlanResponse(BaseModel):
    """DOE plan response"""

    id: int
    name: str
    layer_type: str
    design_type: str
    factors: Dict[str, List[float]]
    description: Optional[str] = None
    created_by: Optional[str] = None
    created_at: datetime
    is_active: bool
    n_runs_planned: int = 0
    n_runs_executed: int = 0

    model_config = ConfigDict(from_attributes=True)


class CMPDoeRunAttach(BaseModel):
    """Attach run to DOE"""

    doe_run_id: int
    run_id: int
    responses: Dict[str, float] = Field(
        ..., description="Response metrics, e.g., {'removal_nm': 500, 'wiwnu_percent': 2.5}"
    )

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Modeling Schemas
# ============================================================================


class CMPPrestonModelTrainRequest(BaseModel):
    """Request to train Preston model"""

    tool_id: int
    platen_id: int
    layer_type: str
    pad_id: Optional[int] = None
    extended_features: List[str] = []  # e.g., ["slurry_flow", "pad_age"]

    model_config = ConfigDict(from_attributes=True)


class CMPPrestonModelResponse(BaseModel):
    """Preston model training response"""

    model_id: int
    tool_id: int
    platen_id: int
    layer_type: str
    k_coeff: float
    intercept: float
    flow_coeff: Optional[float] = None
    pad_age_coeff: Optional[float] = None
    rmse: float
    r2: float
    mae: float
    n_samples: int
    features_used: List[str]
    fit_date: datetime

    model_config = ConfigDict(from_attributes=True)


class CMPResponseSurfaceTrainRequest(BaseModel):
    """Request to train response surface model"""

    doe_plan_id: int
    target_metric: str  # e.g., "removal_nm", "wiwnu_percent"
    model_type: str = "rf"  # "linear", "rf", "gbm"
    test_size: float = 0.2

    model_config = ConfigDict(from_attributes=True)


class CMPResponseSurfaceModelResponse(BaseModel):
    """Response surface model response"""

    model_id: int
    doe_plan_id: int
    model_type: str
    target_metric: str
    model_path: str
    features: List[str]
    r2_train: float
    r2_val: float
    mae_train: float
    mae_val: float
    rmse_train: float
    rmse_val: float
    n_samples_train: int
    n_samples_val: int
    train_date: datetime

    model_config = ConfigDict(from_attributes=True)


class MRRPredictionRequest(BaseModel):
    """Request MRR prediction"""

    recipe_id: int

    model_config = ConfigDict(from_attributes=True)


class MRRPredictionResponse(BaseModel):
    """MRR prediction response"""

    recipe_id: int
    recipe_name: str
    layer_type: str
    predicted_mrr_nm_per_min: float
    zone_predictions: List[Dict[str, Any]] = []
    model_used: str  # Description of which Preston model was used

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Optimization Schemas
# ============================================================================


class CMPRecipeOptimizationRequest(BaseModel):
    """Request recipe optimization"""

    layer_type: str
    target_removal_nm: float
    constraints: Dict[str, float] = Field(
        default_factory=dict,
        description="Constraints like {'max_wiwnu_percent': 3.0, 'max_dishing_nm': 50, 'max_polish_time_s': 120}",
    )
    tool_id: Optional[int] = None
    platen_id: Optional[int] = None

    model_config = ConfigDict(from_attributes=True)


class CMPRecipeOptimizationResponse(BaseModel):
    """Recipe optimization response"""

    layer_type: str
    target_removal_nm: float
    constraints_applied: Dict[str, float]

    # Suggested parameters
    suggested_pressure_psi: float
    suggested_platen_speed_rpm: float
    suggested_head_speed_rpm: float
    suggested_slurry_flow_sccm: float
    suggested_time_s: float

    # Predicted outcomes
    predicted_removal_nm: float
    predicted_wiwnu_percent: Optional[float] = None
    predicted_dishing_nm: Optional[float] = None
    predicted_mrr_nm_per_min: float

    # Optimization info
    optimization_method: str
    iterations: int
    success: bool
    message: str

    model_config = ConfigDict(from_attributes=True)


class CMPZoneOptimizationRequest(BaseModel):
    """Request zone pressure optimization"""

    recipe_id: int
    max_iterations: int = 50
    target_wiwnu_percent: float = 2.0

    model_config = ConfigDict(from_attributes=True)


class CMPZoneOptimizationResponse(BaseModel):
    """Zone pressure optimization response"""

    recipe_id: int
    recipe_name: str
    original_zone_pressures: List[float]
    optimized_zone_pressures: List[float]
    original_predicted_wiwnu: float
    optimized_predicted_wiwnu: float
    improvement_percent: float
    iterations_used: int
    success: bool
    message: str

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Anomaly Detection Schemas
# ============================================================================


class AnomalyTrainRequest(BaseModel):
    """Request to train anomaly detector"""

    min_samples: int = 30
    contamination: float = 0.1  # Expected fraction of anomalies

    model_config = ConfigDict(from_attributes=True)


class AnomalyTrainResponse(BaseModel):
    """Anomaly training response"""

    model_path: str
    n_samples: int
    n_features: int
    contamination: float
    train_date: datetime
    feature_list: List[str]

    model_config = ConfigDict(from_attributes=True)


class AnomalyScoreResponse(BaseModel):
    """Anomaly score for a run"""

    run_id: int
    anomaly_score: float  # Negative for outliers in IsolationForest
    anomaly_probability: float  # 0-1, higher = more anomalous
    is_anomaly: bool
    features_used: List[str]
    model_path: str

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# FDC Schemas
# ============================================================================


class FdcFeaturesResponse(BaseModel):
    """Extracted FDC features"""

    run_id: int
    features: Dict[str, float]  # e.g., {"friction_mean": 0.5, "motor_current_std": 0.1, ...}
    signal_types_processed: List[str]

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Generic Response Schemas
# ============================================================================


class MessageResponse(BaseModel):
    """Generic message response"""

    message: str
    success: bool = True
    details: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(from_attributes=True)


class HealthResponse(BaseModel):
    """Health check response"""

    status: str
    module: str
    database: str
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


# ---------------------------------------------------------------------------
# Run listing (Phase 1.4 — parity with the other MES modules)
# ---------------------------------------------------------------------------


class CMPRunListItem(BaseModel):
    """Compact run row for the MES runs table."""

    id: int
    lot_id: str
    tool_id: int
    platen_id: int
    head_id: int
    recipe_id: Optional[int] = None
    product_name: Optional[str] = None
    device_layer: Optional[str] = None
    wafer_count: int
    status: str
    start_time: datetime
    end_time: Optional[datetime] = None
    mean_removal_nm: Optional[float] = None
    std_removal_nm: Optional[float] = None


class CMPRunListResponse(BaseModel):
    runs: List[CMPRunListItem]
    total: int
    limit: int
    offset: int

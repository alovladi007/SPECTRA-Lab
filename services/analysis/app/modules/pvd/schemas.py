"""
PVD Module - Pydantic Schemas
API request and response models
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict

from app.modules.pvd.models import ToolType, ChamberType, TargetStatus, RunStatus, AdhesionResult

# ============================================================================
# Tool Schemas
# ============================================================================


class PVDToolBase(BaseModel):
    name: str = Field(..., max_length=100)
    oem: str = Field(..., max_length=100)
    model: str = Field(..., max_length=100)
    location: Optional[str] = Field(None, max_length=100)
    tool_type: ToolType
    notes: Optional[str] = None


class PVDToolCreate(PVDToolBase):
    pass


class PVDToolResponse(PVDToolBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Chamber Schemas
# ============================================================================


class PVDChamberBase(BaseModel):
    tool_id: int
    name: str = Field(..., max_length=100)
    chamber_type: ChamberType
    base_pressure_spec: Optional[float] = None
    max_power_kw: Optional[float] = None
    notes: Optional[str] = None


class PVDChamberCreate(PVDChamberBase):
    pass


class PVDChamberResponse(PVDChamberBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Target Schemas
# ============================================================================


class PVDTargetBase(BaseModel):
    chamber_id: int
    material: str = Field(..., max_length=100)
    target_id: str = Field(..., max_length=100)
    installation_date: Optional[datetime] = None
    lifetime_wafer_count: int = 0
    status: TargetStatus = TargetStatus.ACTIVE
    notes: Optional[str] = None


class PVDTargetCreate(PVDTargetBase):
    pass


class PVDTargetResponse(PVDTargetBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Recipe Schemas
# ============================================================================


class PVDRecipeBase(BaseModel):
    chamber_id: int
    name: str = Field(..., max_length=200)
    description: Optional[str] = None
    film_name: str = Field(..., max_length=100)
    layer_name: Optional[str] = Field(None, max_length=100)
    power_w: Optional[float] = None
    pressure_mtorr: Optional[float] = None
    argon_flow_sccm: Optional[float] = None
    reactive_gas_flow_sccm: Optional[float] = None
    bias_voltage_v: Optional[float] = None
    substrate_temp_c: Optional[float] = None
    rotation_speed_rpm: Optional[float] = None
    nominal_thickness_nm: Optional[float] = None
    nominal_rate_nm_per_min: Optional[float] = None
    nominal_time_s: Optional[float] = None


class PVDRecipeCreate(PVDRecipeBase):
    pass


class PVDRecipeResponse(PVDRecipeBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Run Schemas
# ============================================================================


class PVDRunBase(BaseModel):
    tool_id: int
    chamber_id: int
    recipe_id: int
    lot_id: str = Field(..., max_length=100)
    wafer_count: int
    product_name: Optional[str] = Field(None, max_length=100)
    device_layer: Optional[str] = Field(None, max_length=100)
    start_time: datetime
    end_time: Optional[datetime] = None
    operator_id: Optional[str] = Field(None, max_length=100)
    status: RunStatus = RunStatus.RUNNING
    notes: Optional[str] = None


class PVDRunCreate(PVDRunBase):
    pass


class PVDRunResponse(PVDRunBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class RunListItem(BaseModel):
    """Compact run item for list views"""

    id: int
    lot_id: str
    chamber_id: int
    recipe_id: int
    wafer_count: int
    start_time: datetime
    end_time: Optional[datetime] = None
    status: RunStatus

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Run Step Schemas
# ============================================================================


class PVDRunStepBase(BaseModel):
    run_id: int
    step_index: int
    step_name: str = Field(..., max_length=100)
    time_s: Optional[float] = None
    power_w: Optional[float] = None
    pressure_mtorr: Optional[float] = None
    argon_flow_sccm: Optional[float] = None
    reactive_gas_flow_sccm: Optional[float] = None
    bias_voltage_v: Optional[float] = None
    substrate_temp_c: Optional[float] = None
    endpoint_detected: bool = False
    notes: Optional[str] = None


class PVDRunStepCreate(PVDRunStepBase):
    pass


class PVDRunStepResponse(PVDRunStepBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Film Measurement Schemas
# ============================================================================


class PVDFilmMeasurementBase(BaseModel):
    run_id: int
    wafer_id: str = Field(..., max_length=100)
    site_id: str = Field(..., max_length=50)
    radius_mm: Optional[float] = None
    theta_deg: Optional[float] = None
    thickness_nm: Optional[float] = None
    sheet_res_ohm_per_sq: Optional[float] = None
    stress_mpa: Optional[float] = None
    defect_density_per_cm2: Optional[float] = None
    adhesion_result: AdhesionResult = AdhesionResult.NOT_TESTED
    adhesion_value_n_per_cm: Optional[float] = None
    measurement_tool: Optional[str] = Field(None, max_length=100)
    measurement_time: Optional[datetime] = None


class PVDFilmMeasurementCreate(PVDFilmMeasurementBase):
    pass


class PVDFilmMeasurementResponse(PVDFilmMeasurementBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# SPC Config Schemas
# ============================================================================


class PVDSPCConfigBase(BaseModel):
    tool_id: int
    chamber_id: int
    metric_name: str = Field(..., max_length=100)
    lcl: float
    ucl: float
    target: float
    warning_limit_low: Optional[float] = None
    warning_limit_high: Optional[float] = None
    lsl: Optional[float] = None
    usl: Optional[float] = None
    window_size: int = 50
    ruleset: str = Field("western_electric_basic", max_length=100)


class PVDSPCConfigCreate(PVDSPCConfigBase):
    pass


class PVDSPCConfigResponse(PVDSPCConfigBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Analytics Response Schemas
# ============================================================================


class ThicknessSummary(BaseModel):
    mean_thickness_nm: float
    std_thickness_nm: float
    min_thickness_nm: float
    max_thickness_nm: float
    uniformity_percent: float
    n_measurements: int


class SheetResSummary(BaseModel):
    mean_sheet_res: float
    std_sheet_res: float
    min_sheet_res: float
    max_sheet_res: float
    uniformity_percent: float
    n_measurements: int


class StressSummary(BaseModel):
    mean_stress_mpa: float
    std_stress_mpa: float
    min_stress_mpa: float
    max_stress_mpa: float
    stress_classification: str  # "tensile", "compressive", "near_neutral"
    n_measurements: int


class AdhesionSummary(BaseModel):
    pass_count: int
    fail_count: int
    failure_rate_percent: float
    mean_adhesion_value: Optional[float]
    n_tested: int


class DepositionRateSummary(BaseModel):
    estimated_rate_nm_per_min: float
    total_dep_time_s: float
    mean_thickness_nm: float


class FaultLikelihood(BaseModel):
    probability: float
    features: Dict[str, float]
    prediction: str  # "in_control" or "fault"


class RunAnalyticsResponse(BaseModel):
    run_id: int
    thickness_summary: Optional[ThicknessSummary] = None
    sheet_res_summary: Optional[SheetResSummary] = None
    stress_summary: Optional[StressSummary] = None
    adhesion_summary: Optional[AdhesionSummary] = None
    deposition_rate: Optional[DepositionRateSummary] = None
    fault_likelihood: Optional[FaultLikelihood] = None


# ============================================================================
# SPC Response Schemas
# ============================================================================


class SPCViolationResponse(BaseModel):
    index: int
    value: float
    rule: str
    severity: str
    description: str


class SPCChartResponse(BaseModel):
    metric_name: str
    tool_id: int
    chamber_id: int
    run_ids: List[int]
    timestamps: List[datetime]
    values: List[float]
    center_line: float
    ucl: float
    lcl: float
    warning_high: Optional[float]
    warning_low: Optional[float]
    usl: Optional[float]
    lsl: Optional[float]
    violations: List[SPCViolationResponse]
    out_of_control_indices: List[int]
    in_control: bool
    cpk: Optional[float] = None


# ============================================================================
# Ingestion Request Schemas
# ============================================================================


class PVDRunLogIngestionRequest(BaseModel):
    file_path: str = Field(..., description="Path to CSV file containing PVD run logs")


class PVDMeasurementIngestionRequest(BaseModel):
    file_path: str = Field(..., description="Path to CSV file containing PVD measurements")


class IngestionResponse(BaseModel):
    success: bool
    message: str
    records_created: int
    details: Dict[str, Any] = {}


# ============================================================================
# Training Response Schema
# ============================================================================


class TrainingResponse(BaseModel):
    success: bool
    model_path: str
    metrics: Dict[str, float]
    training_size: int
    feature_importance: Optional[Dict[str, float]] = None


# ============================================================================
# Additional Response Schemas
# ============================================================================


class SPCConfigCreate(PVDSPCConfigCreate):
    """Alias for compatibility"""

    pass


class SPCConfigResponse(PVDSPCConfigResponse):
    """Alias for compatibility"""

    pass


class IngestionStatsResponse(BaseModel):
    """Statistics from data ingestion"""

    runs_created: int
    measurements_created: int
    errors: List[str] = []
    warnings: List[str] = []
    processing_time_seconds: float


class FaultClassifierTrainingResponse(BaseModel):
    """Response from fault classifier training"""

    success: bool
    model_path: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    training_samples: int
    validation_samples: int
    feature_importance: Optional[Dict[str, float]] = None


class FaultLikelihoodResponse(BaseModel):
    """Fault likelihood prediction response"""

    run_id: int
    fault_probability: float
    prediction: str  # "in_control" or "fault"
    confidence: float
    contributing_features: Dict[str, float]
    timestamp: datetime

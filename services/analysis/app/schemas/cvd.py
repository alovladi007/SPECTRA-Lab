"""
CVD Platform - Pydantic v2 Schemas
Comprehensive API validation schemas for all CVD variants
"""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator
from enum import Enum

# ============================================================================
# Enums
# ============================================================================


class PressureMode(str, Enum):
    """CVD Pressure Mode"""

    APCVD = "APCVD"  # Atmospheric Pressure
    LPCVD = "LPCVD"  # Low Pressure
    UHVCVD = "UHVCVD"  # Ultra-High Vacuum
    PECVD = "PECVD"  # Plasma-Enhanced
    HDP_CVD = "HDP_CVD"  # High-Density Plasma
    SACVD = "SACVD"  # Sub-Atmospheric


class EnergyMode(str, Enum):
    """CVD Energy Activation Mode"""

    THERMAL = "thermal"  # Pure thermal activation
    PLASMA = "plasma"  # Plasma-enhanced
    HOT_WIRE = "hot_wire"  # Hot-wire/filament
    LASER = "laser"  # Laser-assisted
    PHOTO = "photo"  # Photo-assisted
    MICROWAVE = "microwave"  # Microwave plasma
    REMOTE_PLASMA = "remote_plasma"  # Remote plasma source
    COMBUSTION = "combustion"  # Combustion CVD


class ReactorType(str, Enum):
    """CVD Reactor Configuration"""

    COLD_WALL = "cold_wall"
    HOT_WALL = "hot_wall"
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    PANCAKE = "pancake"
    SHOWERHEAD = "showerhead"
    ROTATING_DISK = "rotating_disk"
    COLD_FINGER = "cold_finger"


class ChemistryType(str, Enum):
    """CVD Chemistry/Precursor Type"""

    MOCVD = "MOCVD"  # Metal-organic
    OMCVD = "OMCVD"  # Organo-metallic
    HCVD = "HCVD"  # Halide
    HYDRIDE = "hydride"  # SiH4, GeH4
    AACVD = "AACVD"  # Aerosol-assisted
    STANDARD = "standard"  # Standard chemistry
    ORGANOMETALLIC = "organometallic"  # Metal alkyls
    HALIDE = "halide"  # Chlorides, fluorides


class RunStatus(str, Enum):
    """CVD Run Status"""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ABORTED = "aborted"
    BLOCKED = "blocked"
    PAUSED = "paused"


class AlarmSeverity(str, Enum):
    """Alarm Severity Level"""

    INFO = "INFO"
    WARNING = "WARNING"
    ALARM = "ALARM"
    CRITICAL = "CRITICAL"


# ============================================================================
# Process Mode Schemas
# ============================================================================


class CVDProcessModeBase(BaseModel):
    """Base schema for CVD Process Mode"""

    name: str = Field(..., min_length=1, max_length=255, description="Process mode name")
    pressure_mode: PressureMode
    energy_mode: EnergyMode
    reactor_type: ReactorType
    chemistry_type: ChemistryType
    variant: Optional[str] = Field(
        None, max_length=100, description="Specific variant name (e.g., 'MOCVD', 'PECVD-ICP')"
    )
    description: Optional[str] = Field(None, description="Process mode description")

    # Capabilities (includes ranges, materials, etc.)
    capabilities: Dict[str, Any] = Field(
        default_factory=dict,
        description="Process capabilities including pressure_range_pa, temperature_range_c, materials, etc.",
    )


class CVDProcessModeCreate(CVDProcessModeBase):
    """Schema for creating a CVD Process Mode"""

    # Ignored server-side — org comes from the token (backward-compat field).
    org_id: Optional[UUID] = None


class CVDProcessModeUpdate(BaseModel):
    """Schema for updating a CVD Process Mode"""

    name: Optional[str] = None
    variant: Optional[str] = None
    description: Optional[str] = None
    capabilities: Optional[Dict[str, Any]] = None


class CVDProcessModeSchema(CVDProcessModeBase):
    """Schema for CVD Process Mode response"""

    id: UUID
    org_id: UUID
    created_at: datetime
    updated_at: Optional[datetime] = None

    @field_validator("capabilities", mode="before")
    @classmethod
    def empty_capabilities(cls, value):
        # The registry permits NULL for modes without a capability description.
        return {} if value is None else value

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Recipe Schemas
# ============================================================================


class CVDRecipeBase(BaseModel):
    """Base schema for CVD Recipe"""

    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    film_target: str = Field(
        ..., max_length=100, description="Target film material (e.g., 'Si3N4', 'SiO2')"
    )

    # Temperature profile (JSONB)
    temperature_profile: Dict[str, Any] = Field(
        ...,
        description="Temperature profile configuration",
        examples=[
            {
                "zones": [
                    {"zone": 1, "setpoint_c": 650, "ramp_rate_c_per_min": 10},
                    {"zone": 2, "setpoint_c": 650, "ramp_rate_c_per_min": 10},
                ],
                "soak_time_s": 300,
            }
        ],
    )

    # Gas flows (JSONB)
    gas_flows: Dict[str, Any] = Field(
        ...,
        description="Gas flow configuration",
        examples=[
            {
                "gases": [
                    {"name": "SiH4", "flow_sccm": 100, "mfc_id": "MFC1"},
                    {"name": "NH3", "flow_sccm": 50, "mfc_id": "MFC2"},
                ],
                "carrier_gas": "N2",
                "carrier_flow_sccm": 1000,
            }
        ],
    )

    # Pressure setpoints (JSONB)
    pressure_setpoints: Dict[str, Any] = Field(
        ...,
        description="Pressure setpoint configuration",
        examples=[
            {"base_pressure_pa": 50, "process_pressure_pa": 200, "throttle_valve_position_pct": 45}
        ],
    )

    # Plasma settings (optional, for PECVD/HDPCVD)
    plasma_settings: Optional[Dict[str, Any]] = Field(
        None,
        description="Plasma configuration (RF/ICP power, frequency, etc.)",
        examples=[
            {
                "rf_power_w": 300,
                "frequency_mhz": 13.56,
                "bias_voltage_v": -150,
                "matching_mode": "auto",
            }
        ],
    )

    # Recipe steps (JSONB)
    recipe_steps: List[Dict[str, Any]] = Field(
        ...,
        description="Sequential recipe steps",
        examples=[
            [
                {"step": 1, "name": "Pumpdown", "duration_s": 60, "action": "evacuate"},
                {"step": 2, "name": "Heatup", "duration_s": 300, "action": "ramp_temperature"},
                {"step": 3, "name": "Stabilize", "duration_s": 120, "action": "stabilize"},
                {"step": 4, "name": "Deposition", "duration_s": 600, "action": "deposit"},
                {"step": 5, "name": "Cooldown", "duration_s": 300, "action": "cool"},
            ]
        ],
    )

    # Process parameters
    thickness_target_nm: float = Field(..., gt=0, description="Target film thickness in nm")
    uniformity_target_pct: Optional[float] = Field(
        None, gt=0, le=100, description="Target uniformity percentage"
    )

    # Metadata
    tags: List[str] = Field(default_factory=list, description="Recipe tags for searching")
    version: int = Field(default=1, description="Recipe version number")


class CVDRecipeCreate(CVDRecipeBase):
    """Schema for creating a CVD Recipe"""

    process_mode_id: UUID
    # Both targets are non-null in storage. Never infer a process target.
    uniformity_target_pct: float = Field(..., gt=0, le=100)
    # Accepted from legacy clients. The authenticated organization takes precedence.
    org_id: Optional[UUID] = None

    model_config = ConfigDict(allow_inf_nan=False)

    @field_validator("recipe_steps")
    @classmethod
    def validate_steps(cls, value: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not value:
            raise ValueError("Recipe must have at least one step")
        for i, step in enumerate(value, start=1):
            order = step.get("step")
            if type(order) is not int or order != i:
                raise ValueError("Number the steps consecutively from 1")
        return value


class CVDRecipeUpdate(BaseModel):
    """Schema for updating a CVD Recipe"""

    name: Optional[str] = None
    description: Optional[str] = None
    film_target: Optional[str] = None
    temperature_profile: Optional[Dict[str, Any]] = None
    gas_flows: Optional[Dict[str, Any]] = None
    pressure_setpoints: Optional[Dict[str, Any]] = None
    plasma_settings: Optional[Dict[str, Any]] = None
    recipe_steps: Optional[List[Dict[str, Any]]] = None
    thickness_target_nm: Optional[float] = None
    uniformity_target_pct: Optional[float] = None
    tags: Optional[List[str]] = None
    version: Optional[int] = None


class CVDRecipeSchema(CVDRecipeBase):
    """Schema for CVD Recipe response"""

    id: UUID
    status: Optional[str] = None
    is_active: bool = False
    process_mode_name: Optional[str] = None
    process_mode_id: UUID
    org_id: UUID
    created_at: datetime
    updated_at: Optional[datetime] = None
    created_by_id: UUID
    approved_by_id: Optional[UUID] = None
    approval_date: Optional[datetime] = None
    approval_rationale: Optional[str] = None
    approved_revision: Optional[str] = None

    # Optional nested process mode
    process_mode: Optional[CVDProcessModeSchema] = None

    model_config = ConfigDict(from_attributes=True)


class CVDRecipeReview(BaseModel):
    """Exact server snapshot shown to an independent simulation reviewer."""

    recipe: CVDRecipeSchema
    review_revision: str


class CVDRecipeApproval(BaseModel):
    """The authenticated reviewer can confirm only the specific draft they viewed."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    review_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    rationale: str = Field(min_length=1, max_length=2000)
    confirm_simulation_only: StrictBool

    @field_validator("confirm_simulation_only")
    @classmethod
    def confirmed(cls, value):
        if value is not True:
            raise ValueError("Confirm that approval is for simulation only")
        return value

    @field_validator("rationale")
    @classmethod
    def readable_rationale(cls, value):
        if "\x00" in value or not any(c.isprintable() and not c.isspace() for c in value):
            raise ValueError("Provide a review rationale")
        return value


# ============================================================================
# Run Schemas
# ============================================================================


class CVDRunBase(BaseModel):
    """Base schema for CVD Run"""

    lot_id: Optional[str] = Field(None, max_length=100)
    wafer_ids: List[str] = Field(default_factory=list, description="List of wafer IDs in this run")
    operator_id: Optional[UUID] = None

    # Actual conditions (may differ from recipe)
    actual_temperature_c: Optional[float] = None
    actual_pressure_pa: Optional[float] = None
    actual_time_s: Optional[float] = None

    # Run metadata
    run_number: Optional[str] = Field(None, max_length=50)
    notes: Optional[str] = None


class CVDRunCreate(CVDRunBase):
    """Schema for creating a CVD Run"""

    cvd_recipe_id: UUID
    process_mode_id: UUID
    instrument_id: UUID
    # Ignored server-side — the org ALWAYS comes from the caller's token
    # (kept optional for backward compat with clients that still send it).
    org_id: Optional[UUID] = None


class CVDRunUpdate(BaseModel):
    """Editable observations only. The worker owns state and lifecycle timestamps."""

    actual_temperature_c: Optional[float] = None
    actual_pressure_pa: Optional[float] = Field(None, ge=0)
    actual_time_s: Optional[float] = Field(None, ge=0)
    notes: Optional[str] = None
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CVDRunSchema(CVDRunBase):
    """Schema for CVD Run response"""

    id: UUID
    cvd_recipe_id: UUID
    process_mode_id: UUID
    instrument_id: UUID
    org_id: UUID
    status: RunStatus
    run_number: Optional[str] = Field(None, max_length=100)
    job_progress: Optional[float] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    start_time: Optional[datetime]
    end_time: Optional[datetime]
    duration_seconds: Optional[float]
    created_at: datetime

    # Optional nested relationships
    recipe: Optional[CVDRecipeSchema] = None
    process_mode: Optional[CVDProcessModeSchema] = None

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Telemetry Schemas
# ============================================================================


class CVDTelemetryCreate(BaseModel):
    """Telemetry point — mirrors the REAL cvd_telemetry columns.

    Audit rewrite: the previous shape (run_id/timestamp/temperatures/
    pressures/gas_flows) described an ORM two generations old; every
    telemetry HTTP route 500'd on first use (POST couldn't construct the
    model, GET couldn't serialize it). The worker's ingestion path always
    used the real columns — only these HTTP surfaces drifted.
    """

    model_config = ConfigDict(allow_inf_nan=False)
    cvd_run_id: UUID
    ts: datetime

    chamber_pressure_torr: Optional[float] = None
    temperature_zones_c: Optional[Dict[str, float]] = Field(
        None, examples=[{"zone_1": 650.2, "zone_2": 649.8, "zone_3": 651.0}]
    )
    gas_flows_sccm: Optional[Dict[str, float]] = Field(
        None, examples=[{"SiH4": 99.8, "NH3": 50.1, "N2": 1005.2}]
    )
    rf_power_w: Optional[float] = None
    rf_reflected_w: Optional[float] = None
    dc_bias_v: Optional[float] = None
    plasma_impedance_ohm: Optional[float] = None
    microwave_power_w: Optional[float] = None
    filament_temp_c: Optional[float] = None
    filament_current_a: Optional[float] = None
    laser_power_w: Optional[float] = None
    laser_energy_mj: Optional[float] = None
    qcm_rate_nm_per_s: Optional[float] = None
    qcm_thickness_nm: Optional[float] = None
    ellipsometer_thickness_nm: Optional[float] = None
    reflectometer_thickness_nm: Optional[float] = None
    deposition_rate_nm_per_min: Optional[float] = None
    plasma_density_proxy: Optional[float] = None
    rga_spectrum_uri: Optional[str] = None


class CVDTelemetrySchema(CVDTelemetryCreate):
    """Schema for CVD Telemetry response"""

    id: UUID

    model_config = ConfigDict(from_attributes=True)


class CVDTelemetryBulkCreate(BaseModel):
    """Schema for bulk telemetry insert"""

    run_id: UUID
    data_points: List[CVDTelemetryCreate] = Field(..., min_length=1, max_length=10000)

    @field_validator("data_points")
    @classmethod
    def validate_all_same_run(cls, v: List[CVDTelemetryCreate], info) -> List[CVDTelemetryCreate]:
        """Ensure all points belong to the declared run"""
        run_id = info.data.get("run_id")
        for point in v:
            if point.cvd_run_id != run_id:
                raise ValueError("All telemetry points must have the same cvd_run_id")
        return v


# ============================================================================
# Result Schemas
# ============================================================================


class CVDResultBase(BaseModel):
    """Base schema for CVD Result"""

    film_material: Optional[str] = Field(None, min_length=1, max_length=100, pattern=r"\S")
    wafer_id: Optional[str] = Field(None, max_length=100)
    measurement_timestamp: Optional[datetime] = None

    # Metrology results
    thickness_nm: Optional[float] = Field(None, gt=0)
    thickness_std_nm: Optional[float] = Field(None, ge=0)
    uniformity_pct: Optional[float] = Field(None, ge=0, le=100)

    # Thickness map (optional, for full wafer mapping)
    thickness_map: Optional[Dict[str, Any]] = Field(
        None,
        description="2D thickness map data",
        examples=[
            {
                "map_type": "radial",
                "points": [
                    {"r_mm": 0, "theta_deg": 0, "thickness_nm": 100.5},
                    {"r_mm": 25, "theta_deg": 0, "thickness_nm": 99.8},
                ],
            }
        ],
    )

    # Additional metrology
    refractive_index: Optional[float] = None
    stress_mpa: Optional[float] = None
    adhesion_score: Optional[float] = Field(None, ge=0, le=100)
    adhesion_test_method: Optional[str] = Field(None, max_length=100)
    composition: Optional[Dict[str, float]] = Field(
        None, description="Film composition (e.g., {'Si': 0.57, 'N': 0.43})"
    )

    # Quality flags
    pass_fail: Optional[bool] = None
    defect_count: Optional[int] = Field(None, ge=0)

    # VM predictions
    vm_predicted_thickness_nm: Optional[float] = None
    vm_confidence: Optional[float] = Field(None, ge=0, le=1)


class CVDResultCreate(CVDResultBase):
    """Schema for creating a CVD Result"""

    run_id: UUID
    source: Literal["submitted"] = "submitted"

    model_config = ConfigDict(allow_inf_nan=False)

    @model_validator(mode="after")
    def require_observation(self):
        measured = (
            self.thickness_nm,
            self.thickness_std_nm,
            self.uniformity_pct,
            self.stress_mpa,
            self.refractive_index,
            self.adhesion_score,
            self.pass_fail,
            self.defect_count,
        )
        if (
            all(value is None for value in measured)
            and not self.composition
            and not self.thickness_map
        ):
            raise ValueError("A submitted result needs at least one observation")
        return self


class CVDResultUpdate(BaseModel):
    """Schema for updating a CVD Result"""

    thickness_nm: Optional[float] = None
    thickness_std_nm: Optional[float] = None
    uniformity_pct: Optional[float] = None
    thickness_map: Optional[Dict[str, Any]] = None
    refractive_index: Optional[float] = None
    stress_mpa: Optional[float] = None
    composition: Optional[Dict[str, float]] = None
    pass_fail: Optional[bool] = None
    defect_count: Optional[int] = None


class CVDResultSchema(CVDResultBase):
    """Schema for CVD Result response"""

    id: UUID
    run_id: UUID
    film_material: str
    source: Literal["submitted", "simulated", "unspecified"]
    # Stored results include zero thickness and observations outside the
    # submission limits. Return those values without clamping or discarding them.
    thickness_nm: Optional[float] = None
    uniformity_pct: Optional[float] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    # Optional nested run
    run: Optional[CVDRunSchema] = None

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# SPC Schemas
# ============================================================================


class CVDSPCSeriesBase(BaseModel):
    """Individual observations. This schema has no stored subgroup/chart configuration."""

    name: Optional[str] = Field(None, min_length=1, max_length=255)
    metric_name: str = Field(..., min_length=1, max_length=100)
    chart_type: Literal["individual"] = "individual"
    ucl: Optional[float] = None
    lcl: Optional[float] = None
    center_line: Optional[float] = None
    usl: Optional[float] = None
    lsl: Optional[float] = None
    process_mode_id: Optional[UUID] = None
    instrument_id: Optional[UUID] = None

    model_config = ConfigDict(allow_inf_nan=False)


class CVDSPCSeriesCreate(CVDSPCSeriesBase):
    """Unsupported options fail validation instead of being silently discarded."""

    org_id: Optional[UUID] = None
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CVDSPCSeriesUpdate(BaseModel):
    """Schema for updating an SPC Series"""

    ucl: Optional[float] = None
    lcl: Optional[float] = None
    center_line: Optional[float] = None
    usl: Optional[float] = None
    lsl: Optional[float] = None
    is_active: Optional[bool] = None


class CVDSPCSeriesSchema(CVDSPCSeriesBase):
    """Schema for SPC Series response"""

    id: UUID
    org_id: UUID
    point_count: int
    violation_count: int
    cp: Optional[float] = None
    cpk: Optional[float] = None
    created_at: datetime
    updated_at: Optional[datetime] = None


class CVDSPCPointBase(BaseModel):
    """Base schema for SPC Point"""

    value: float
    subgroup_id: None = None

    # Violations
    out_of_control: bool = False
    violation_rules: List[str] = Field(
        default_factory=list, description="List of violated rules (e.g., ['rule_1', 'rule_2'])"
    )


class CVDSPCPointCreate(CVDSPCPointBase):
    """Schema for creating an SPC Point"""

    series_id: UUID
    run_id: Optional[UUID] = None
    timestamp: datetime
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="after")
    def check_rule_flags(self):
        if any(not rule.strip() for rule in self.violation_rules):
            raise ValueError("Violation names cannot be blank")
        if self.violation_rules and not self.out_of_control:
            raise ValueError("A rule violation requires an out-of-control flag")
        return self


class CVDSPCPointSchema(CVDSPCPointBase):
    """Schema for SPC Point response"""

    id: UUID
    series_id: UUID
    run_id: Optional[UUID]
    timestamp: datetime
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Advanced Query Schemas
# ============================================================================


class CVDRunQuery(BaseModel):
    """Schema for querying CVD runs"""

    org_id: Optional[UUID] = None
    process_mode_id: Optional[UUID] = None
    cvd_recipe_id: Optional[UUID] = None
    instrument_id: Optional[UUID] = None
    status: Optional[RunStatus] = None
    lot_id: Optional[str] = None

    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None

    # Pagination
    skip: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1, le=1000)

    # Sorting
    sort_by: Literal[
        "created_at", "id", "status", "start_time", "end_time", "duration_seconds", "run_number"
    ] = "created_at"
    sort_desc: bool = Field(default=True, description="Sort descending")


class CVDAnalyticsRequest(BaseModel):
    """Schema for analytics request"""

    metric: str = Field(..., description="Metric to analyze (e.g., 'thickness', 'uniformity')")
    aggregation: str = Field(
        default="mean", description="Aggregation function (mean, median, std, min, max)"
    )

    # Organization always comes from the authenticated user.
    org_id: Optional[UUID] = None
    process_mode_id: Optional[UUID] = None
    cvd_recipe_id: Optional[UUID] = None
    instrument_id: Optional[UUID] = None

    start_date: datetime
    end_date: datetime

    # Grouping
    group_by: Optional[List[str]] = Field(
        None, description="Group by fields (e.g., ['cvd_recipe_id', 'instrument_id'])"
    )

    # Time binning
    time_bin: Optional[str] = Field(None, description="Time bin size (e.g., '1h', '1d', '1w')")


class CVDAnalyticsResponse(BaseModel):
    """Schema for analytics response"""

    metric: str
    aggregation: str
    data: List[Dict[str, Any]] = Field(
        ...,
        description="Analytics results",
        examples=[
            [
                {"timestamp": "2024-01-01T00:00:00Z", "value": 100.5, "count": 25},
                {"timestamp": "2024-01-02T00:00:00Z", "value": 101.2, "count": 30},
            ]
        ],
    )
    summary: Dict[str, Any] = Field(
        ...,
        description="Summary statistics",
        examples=[{"total_count": 55, "mean": 100.85, "std": 2.3, "min": 95.2, "max": 105.8}],
    )


# ============================================================================
# Alarm Schemas
# ============================================================================


class CVDAlarmBase(BaseModel):
    """Base schema for CVD Alarm"""

    severity: AlarmSeverity
    alarm_type: str = Field(
        ..., max_length=100, description="Alarm type (e.g., 'temperature_high', 'pressure_low')"
    )
    message: str = Field(..., description="Alarm message")

    # Context
    parameter_name: Optional[str] = Field(None, max_length=100)
    parameter_value: Optional[float] = None
    threshold_value: Optional[float] = None


class CVDAlarmCreate(CVDAlarmBase):
    """Schema for creating a CVD Alarm"""

    run_id: Optional[UUID] = None
    instrument_id: Optional[UUID] = None
    timestamp: datetime


class CVDAlarmSchema(CVDAlarmBase):
    """Schema for CVD Alarm response"""

    id: UUID
    run_id: Optional[UUID]
    instrument_id: Optional[UUID]
    timestamp: datetime
    acknowledged: bool
    acknowledged_by: Optional[UUID]
    acknowledged_at: Optional[datetime]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CVDAlarmAcknowledge(BaseModel):
    """Schema for acknowledging an alarm"""

    alarm_id: UUID
    acknowledged_by: UUID
    notes: Optional[str] = None


# ============================================================================
# Control Action Schemas
# ============================================================================


class CVDControlActionBase(BaseModel):
    """Base schema for Control Action (R2R, FDC)"""

    controller_type: str = Field(
        ..., max_length=50, description="Controller type (e.g., 'R2R_EWMA', 'MPC', 'PID')"
    )
    action_type: str = Field(
        ..., max_length=50, description="Action type (e.g., 'adjust_temperature', 'adjust_time')"
    )

    # Target and adjustment
    target_value: float
    measured_value: float
    error: float

    # Control action
    adjustment: Dict[str, Any] = Field(
        ...,
        description="Adjustment parameters",
        examples=[{"parameter": "process_time_s", "old_value": 600, "new_value": 620, "delta": 20}],
    )

    # Applied?
    applied: bool = False
    applied_at: Optional[datetime] = None


class CVDControlActionCreate(CVDControlActionBase):
    """Schema for creating a Control Action"""

    run_id: UUID
    cvd_recipe_id: UUID
    timestamp: datetime


class CVDControlActionSchema(CVDControlActionBase):
    """Schema for Control Action response"""

    id: UUID
    run_id: UUID
    cvd_recipe_id: UUID
    timestamp: datetime
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Batch Operations
# ============================================================================


class CVDBatchRunCreate(BaseModel):
    """Schema for creating batch CVD runs"""

    cvd_recipe_id: UUID
    process_mode_id: UUID
    instrument_id: UUID
    # Ignored server-side — org comes from the token (backward-compat field).
    org_id: Optional[UUID] = None
    lot_id: str = Field(..., min_length=1, max_length=100)
    wafer_ids: List[str] = Field(
        ..., min_length=1, max_length=25, description="List of wafer IDs (max 25)"
    )
    operator_id: Optional[UUID] = None

    @field_validator("lot_id")
    @classmethod
    def require_lot(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Enter a lot ID")
        return v.strip()

    @field_validator("wafer_ids")
    @classmethod
    def validate_unique_wafers(cls, v: List[str]) -> List[str]:
        """Ensure wafer IDs are unique"""
        v = [x.strip() for x in v]
        if any(not x or len(x) > 100 for x in v):
            raise ValueError("Wafer IDs must have 1 to 100 characters")
        if len(v) != len(set(v)):
            raise ValueError("Wafer IDs must be unique")
        return v


class CVDBatchRunResponse(BaseModel):
    """Schema for batch run creation response"""

    run_ids: List[UUID]
    lot_id: str
    total_runs: int
    status: str


# ============================================================================
# Export Schemas
# ============================================================================


class CVDExportRequest(BaseModel):
    """Schema for data export request"""

    export_type: str = Field(
        ..., description="Export type (e.g., 'runs', 'telemetry', 'results', 'spc')"
    )
    format: str = Field(default="csv", description="Export format (csv, json, parquet)")

    # Organization always comes from the authenticated user.
    org_id: Optional[UUID] = None
    start_date: datetime
    end_date: datetime

    cvd_recipe_ids: Optional[List[UUID]] = None
    instrument_ids: Optional[List[UUID]] = None

    # Options
    include_telemetry: bool = False
    include_results: bool = True


class CVDExportResponse(BaseModel):
    """Schema for export response"""

    export_id: UUID
    status: str
    file_url: Optional[str] = None
    file_size_bytes: Optional[int] = None
    record_count: int
    created_at: datetime
    expires_at: datetime

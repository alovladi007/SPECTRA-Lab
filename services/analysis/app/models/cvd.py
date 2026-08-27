"""
SQLAlchemy models for CVD module
Supports all CVD variants with unified data model

NOTE: For CVD tool drivers and HIL simulators, see:
    services/analysis/app/drivers/
    - CVDTool Protocol interface
    - Physics-based HIL simulator
    - Vendor-agnostic driver stubs (APCVD, LPCVD, PECVD, MOCVD, etc.)
    - Communication adapters (SCPI, OPC-UA, SECS-II)
"""

from sqlalchemy import (
    CheckConstraint,
    Index,
    Column,
    String,
    Float,
    Integer,
    Boolean,
    Text,
    DateTime,
    ForeignKey,
    Enum as SQLEnum,
)

# Cross-dialect shims (Phase 4.1): PG UUID/JSONB natively, String(36)/
# JSON on SQLite so test fixtures can create the full shared metadata.
from services.shared.db.types import JSONBCompat as JSONB, UUIDCompat as UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from enum import Enum
import uuid
import sys
from pathlib import Path

# Add services/shared to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "shared"))

# Canonical Base import — registers this model on the single shared
# metadata (services.shared.db.base.Base) that alembic + autogenerate +
# the SQLite test create_all all use. The legacy `from db.base import Base`
# loaded a SEPARATE Base instance (PYTHONPATH exposes the same base.py under
# two names), producing a divergent metadata invisible to alembic. See
# services/process_control/app/models/iv_sweep.py for the same fix + rationale.
from services.shared.db.base import Base


def _enum_values(enum_cls):
    """values_callable so SQLAlchemy persists the lowercase enum VALUE
    ('thermal') that the DB enum stores, not the member NAME ('THERMAL').
    Without it inserts with a name!=value member 500 with "invalid input value
    for enum ...". Same fix as CVDRun.status (already applied below), the shared
    enums (migration 0014), and the oxidation enums.
    """
    return [e.value for e in enum_cls]


# Enums for CVD classifications
class PressureMode(str, Enum):
    """CVD pressure regimes"""

    APCVD = "APCVD"  # Atmospheric pressure
    LPCVD = "LPCVD"  # Low pressure
    UHVCVD = "UHVCVD"  # Ultra-high vacuum
    PECVD = "PECVD"  # Plasma-enhanced
    HDP_CVD = "HDP_CVD"  # High-density plasma
    SACVD = "SACVD"  # Sub-atmospheric


class EnergyMode(str, Enum):
    """CVD energy/activation methods"""

    THERMAL = "thermal"
    PLASMA = "plasma"
    HOT_WIRE = "hot_wire"
    LASER = "laser"
    PHOTO = "photo"
    MICROWAVE = "microwave"
    REMOTE_PLASMA = "remote_plasma"
    COMBUSTION = "combustion"


class ReactorType(str, Enum):
    """CVD reactor configurations"""

    COLD_WALL = "cold_wall"
    HOT_WALL = "hot_wall"
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    PANCAKE = "pancake"
    SHOWERHEAD = "showerhead"
    ROTATING_DISK = "rotating_disk"
    COLD_FINGER = "cold_finger"


class ChemistryType(str, Enum):
    """CVD chemistry classifications"""

    MOCVD = "MOCVD"  # Metal-organic
    OMCVD = "OMCVD"  # Organo-metallic
    HCVD = "HCVD"  # Halide
    HYDRIDE = "hydride"
    AACVD = "AACVD"  # Aerosol-assisted
    STANDARD = "standard"
    ORGANOMETALLIC = "organometallic"
    HALIDE = "halide"


class RunStatus(str, Enum):
    """CVD run status"""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ABORTED = "aborted"
    BLOCKED = "blocked"
    PAUSED = "paused"


class AdhesionClass(str, Enum):
    """Film adhesion classification"""

    POOR = "POOR"
    MARGINAL = "MARGINAL"
    GOOD = "GOOD"
    EXCELLENT = "EXCELLENT"


class StressType(str, Enum):
    """Film stress classification"""

    TENSILE = "TENSILE"  # Positive stress
    COMPRESSIVE = "COMPRESSIVE"  # Negative stress
    MIXED = "MIXED"  # Both tensile and compressive regions
    NEUTRAL = "NEUTRAL"  # Negligible stress


class CVDProcessMode(Base):
    """
    CVD process mode definition
    Represents a specific combination of pressure/energy/reactor/chemistry
    """

    __tablename__ = "cvd_process_modes"
    __table_args__ = (Index("ix_cvd_process_modes_org", "organization_id"),)

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # Phase 2.2b: DB column renamed to organization_id (RLS/OrgSession
    # convention, migration 0020); the Python attribute stays org_id so
    # the ~250 existing references keep working.
    org_id = Column("organization_id", UUID(as_uuid=True), nullable=False, index=True)

    name = Column(String(255), nullable=False)
    # pressure_mode's DB enum stores UPPERCASE values that match the member
    # NAMES (APCVD="APCVD"), so it needs no values_callable. The other three
    # store lowercase values that differ from the member names.
    pressure_mode = Column(
        # name= pins the ESTABLISHED pg type (pressure_mode_enum); without it
        # SQLAlchemy derives "pressuremode" and autogenerate diffs forever.
        SQLEnum(PressureMode, name="pressure_mode_enum", values_callable=_enum_values),
        nullable=False,
    )
    energy_mode = Column(
        SQLEnum(EnergyMode, name="energy_mode_enum", values_callable=_enum_values),
        nullable=False,
    )
    reactor_type = Column(
        SQLEnum(ReactorType, name="reactor_type_enum", values_callable=_enum_values),
        nullable=False,
    )
    chemistry_type = Column(
        SQLEnum(ChemistryType, name="chemistry_type_enum", values_callable=_enum_values),
        nullable=False,
    )
    variant = Column(String(100), nullable=True)  # ALCVD, pulsed, hybrid, SACVD, etc.

    description = Column(Text, nullable=True)
    default_recipes = Column(JSONB, nullable=True)
    capabilities = Column(JSONB, nullable=True)
    default_targets = Column(
        JSONB,
        nullable=True,
        comment="Default film types and typical thickness/stress/adhesion ranges",
    )

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    recipes = relationship("CVDRecipe", back_populates="process_mode")
    runs = relationship("CVDRun", back_populates="process_mode")

    def __repr__(self):
        return f"<CVDProcessMode {self.name} ({self.pressure_mode}-{self.energy_mode}-{self.reactor_type})>"

    @property
    def full_classification(self) -> str:
        """Get full classification string"""
        parts = [
            self.pressure_mode.value,
            self.energy_mode.value,
            self.reactor_type.value,
            self.chemistry_type.value,
        ]
        if self.variant:
            parts.append(self.variant)
        return " - ".join(parts)


class CVDRecipe(Base):
    """
    CVD recipe definition
    Supports all CVD variants with flexible JSONB fields
    """

    __tablename__ = "cvd_recipes"
    __table_args__ = (
        Index("ix_cvd_recipes_org", "organization_id"),
        Index("ix_cvd_recipes_process_mode", "process_mode_id"),
        # Mirrors migration 0006 — alembic >=1.19 compares CHECKs.
        CheckConstraint(
            "status IN ('draft', 'approved', 'deprecated', 'archived')",
            name="ck_cvd_recipes_status",
        ),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    org_id = Column("organization_id", UUID(as_uuid=True), nullable=False, index=True)

    name = Column(String(255), nullable=False)
    version = Column(Integer, nullable=False, default=1)
    process_mode_id = Column(
        UUID(as_uuid=True), ForeignKey("cvd_process_modes.id", ondelete="RESTRICT"), nullable=False
    )

    # Film targets
    film_target = Column(String(100), nullable=False)
    film_material = Column(
        String(100),
        nullable=True,
        comment="Specific film material (e.g., SiO₂, Si₃N₄, TiN, GaN, DLC)",
        index=True,
    )
    thickness_target_nm = Column(Float, nullable=False)
    uniformity_target_pct = Column(Float, nullable=False)
    target_stress_mpa = Column(
        Float, nullable=True, comment="Target film stress in MPa (tensile>0, compressive<0)"
    )
    target_stress_type = Column(
        SQLEnum(StressType, name="stress_type_enum", create_type=False),
        nullable=True,
        comment="Expected stress type",
    )
    target_adhesion_class = Column(
        SQLEnum(AdhesionClass, name="adhesion_class_enum", create_type=False),
        nullable=True,
        comment="Target adhesion class",
    )
    target_adhesion_score = Column(Float, nullable=True, comment="Target adhesion score (0-100)")

    # Process parameters (JSONB for flexibility)
    temperature_profile = Column(JSONB, nullable=False)
    pressure_setpoints = Column(JSONB, nullable=False)
    pressure_profile_torr = Column(
        JSONB, nullable=True, comment="Detailed pressure profile vs time"
    )
    gas_flows = Column(JSONB, nullable=False)

    # Variant-specific settings
    plasma_settings = Column(JSONB, nullable=True)
    filament_settings = Column(JSONB, nullable=True)
    laser_settings = Column(JSONB, nullable=True)
    pulsing_scheme = Column(JSONB, nullable=True)

    # Recipe steps
    recipe_steps = Column(JSONB, nullable=False)

    # Safety
    safety_hazard_level = Column(Integer, nullable=False, default=1)
    required_interlocks = Column(JSONB, nullable=True)

    # Metadata
    status = Column(String(50), nullable=False, default="draft")
    approval_date = Column(DateTime(timezone=True), nullable=True)
    approved_by_id = Column(UUID(as_uuid=True), nullable=True)
    custom_metadata = Column(JSONB, nullable=True)

    created_by_id = Column(UUID(as_uuid=True), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    process_mode = relationship("CVDProcessMode", back_populates="recipes")
    runs = relationship("CVDRun", back_populates="recipe")

    def __repr__(self):
        return f"<CVDRecipe {self.name} v{self.version} ({self.film_target})>"


class CVDRun(Base):
    """
    CVD run execution
    Tracks a single CVD process run
    """

    __tablename__ = "cvd_runs"
    __table_args__ = (
        Index("ix_cvd_runs_org", "organization_id"),
        Index("ix_cvd_runs_recipe", "cvd_recipe_id"),
        Index("ix_cvd_runs_status", "status"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    org_id = Column("organization_id", UUID(as_uuid=True), nullable=False, index=True)
    run_number = Column(String(100), nullable=False, unique=True)

    # Relationships
    cvd_recipe_id = Column(
        UUID(as_uuid=True), ForeignKey("cvd_recipes.id", ondelete="RESTRICT"), nullable=False
    )
    process_mode_id = Column(
        UUID(as_uuid=True), ForeignKey("cvd_process_modes.id", ondelete="RESTRICT"), nullable=False
    )
    instrument_id = Column(UUID(as_uuid=True), nullable=False)
    sample_id = Column(UUID(as_uuid=True), nullable=True)
    wafer_id = Column(UUID(as_uuid=True), nullable=True)

    # Status. The DB enum `run_status_enum` stores the lowercase VALUES
    # ('running'), but SQLAlchemy's Enum defaults to persisting the member
    # NAME ('RUNNING') — so without values_callable every status bind/read
    # fails with "invalid input value for enum run_status_enum". Same fix as
    # the shared enums in migration 0014.
    status = Column(
        SQLEnum(
            RunStatus,
            name="run_status_enum",
            values_callable=lambda obj: [e.value for e in obj],
        ),
        nullable=False,
        default=RunStatus.QUEUED,
    )
    start_time = Column(DateTime(timezone=True), nullable=True)
    end_time = Column(DateTime(timezone=True), nullable=True)
    duration_seconds = Column(Float, nullable=True)

    # Pre/post flight
    preflight_summary = Column(JSONB, nullable=True)
    postflight_summary = Column(JSONB, nullable=True)

    # Error tracking
    error_code = Column(String(100), nullable=True)
    error_message = Column(Text, nullable=True)
    fault_data = Column(JSONB, nullable=True)

    # Job queue
    celery_task_id = Column(String(255), nullable=True, index=True)
    job_progress = Column(Float, nullable=True, default=0.0)

    # Metadata
    operator_id = Column(UUID(as_uuid=True), nullable=False)
    custom_metadata = Column(JSONB, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Object-storage pointers (Session 6.1) — exports/blobs land in S3,
    # not the DB. Both nullable: legacy rows + runs that haven't generated
    # exports yet leave these null.
    report_s3_key = Column(String(512), nullable=True)
    telemetry_s3_key = Column(String(512), nullable=True)

    # Relationships
    recipe = relationship("CVDRecipe", back_populates="runs")
    process_mode = relationship("CVDProcessMode", back_populates="runs")
    telemetry = relationship("CVDTelemetry", back_populates="run", cascade="all, delete-orphan")
    result = relationship(
        "CVDResult", back_populates="run", uselist=False, cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<CVDRun {self.run_number} ({self.status.value})>"

    @property
    def is_complete(self) -> bool:
        return self.status in [RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.ABORTED]

    @property
    def is_active(self) -> bool:
        return self.status in [RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.PAUSED]


class CVDTelemetry(Base):
    """
    CVD telemetry time-series data
    High-frequency sensor data during run
    """

    __tablename__ = "cvd_telemetry"
    __table_args__ = (Index("ix_cvd_telemetry_run_ts", "cvd_run_id", "ts"),)

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    org_id = Column("organization_id", UUID(as_uuid=True), nullable=False, index=True)
    cvd_run_id = Column(
        UUID(as_uuid=True),
        ForeignKey("cvd_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ts = Column(DateTime(timezone=True), nullable=False, index=True)

    # Core measurements
    chamber_pressure_torr = Column(Float, nullable=True)
    temperature_zones_c = Column(JSONB, nullable=True)
    gas_flows_sccm = Column(JSONB, nullable=True)

    # Plasma measurements
    rf_power_w = Column(Float, nullable=True)
    rf_reflected_w = Column(Float, nullable=True)
    dc_bias_v = Column(Float, nullable=True)
    plasma_impedance_ohm = Column(Float, nullable=True)
    microwave_power_w = Column(Float, nullable=True)

    # Hot-wire measurements
    filament_temp_c = Column(Float, nullable=True)
    filament_current_a = Column(Float, nullable=True)

    # Laser measurements
    laser_power_w = Column(Float, nullable=True)
    laser_energy_mj = Column(Float, nullable=True)

    # In-situ metrology
    qcm_rate_nm_per_s = Column(Float, nullable=True)
    qcm_thickness_nm = Column(Float, nullable=True)
    ellipsometer_thickness_nm = Column(Float, nullable=True)
    reflectometer_thickness_nm = Column(Float, nullable=True)

    # Derived values
    deposition_rate_nm_per_min = Column(Float, nullable=True)
    plasma_density_proxy = Column(Float, nullable=True)

    # References
    rga_spectrum_uri = Column(String(500), nullable=True)
    oes_spectrum_uri = Column(String(500), nullable=True)

    # Other signals
    other_signals = Column(JSONB, nullable=True)

    # Relationships
    run = relationship("CVDRun", back_populates="telemetry")

    def __repr__(self):
        return f"<CVDTelemetry run={self.cvd_run_id} ts={self.ts}>"


class CVDResult(Base):
    """
    CVD run results
    Post-process measurements and analysis
    """

    __tablename__ = "cvd_results"
    __table_args__ = (Index("ix_cvd_results_org", "organization_id"),)

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    org_id = Column("organization_id", UUID(as_uuid=True), nullable=False, index=True)
    cvd_run_id = Column(
        UUID(as_uuid=True),
        ForeignKey("cvd_runs.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )

    # Film properties
    film_material = Column(String(100), nullable=False, index=True)

    # =========================================================================
    # Thickness Characterization
    # =========================================================================
    thickness_mean_nm = Column(Float, nullable=True)
    thickness_std_nm = Column(Float, nullable=True)
    thickness_uniformity_pct = Column(Float, nullable=True)
    thickness_wiw_uniformity_pct = Column(Float, nullable=True, comment="Within-wafer uniformity %")
    thickness_wtw_uniformity_pct = Column(
        Float, nullable=True, comment="Wafer-to-wafer uniformity %"
    )
    thickness_min_nm = Column(Float, nullable=True)
    thickness_max_nm = Column(Float, nullable=True)
    thickness_map = Column(JSONB, nullable=True, comment="Thickness map data")
    thickness_map_uri = Column(String(500), nullable=True, comment="URI to wafer map file")
    conformality_ratio = Column(Float, nullable=True, comment="Bottom/top step coverage ratio")

    # =========================================================================
    # Stress Characterization
    # =========================================================================
    stress_mpa = Column(Float, nullable=True, comment="Legacy single stress value")
    stress_mpa_mean = Column(Float, nullable=True, comment="Mean film stress in MPa")
    stress_mpa_std = Column(Float, nullable=True, comment="Standard deviation of stress")
    stress_mpa_min = Column(Float, nullable=True, comment="Minimum stress value")
    stress_mpa_max = Column(Float, nullable=True, comment="Maximum stress value")
    stress_type = Column(
        SQLEnum(StressType, name="stress_type_enum", create_type=False),
        nullable=True,
        comment="Stress classification",
        index=True,
    )
    stress_measurement_method = Column(
        String(100), nullable=True, comment="Method: wafer_curvature_Stoney, XRD, nanoindentation"
    )
    stress_distribution_uri = Column(
        String(500), nullable=True, comment="URI to stress distribution map"
    )
    stress_gradient_mpa_per_nm = Column(
        Float, nullable=True, comment="Stress gradient through film"
    )

    # =========================================================================
    # Adhesion Characterization (NEW)
    # =========================================================================
    adhesion_score = Column(Float, nullable=True, comment="Adhesion score (0-100)")
    adhesion_class = Column(
        SQLEnum(AdhesionClass, name="adhesion_class_enum", create_type=False),
        nullable=True,
        comment="Adhesion classification",
        index=True,
    )
    adhesion_test_method = Column(
        String(100),
        nullable=True,
        comment="Method: tape_test, scratch_test, four_point_bend, nanoindentation, stud_pull",
    )
    adhesion_critical_load_n = Column(Float, nullable=True, comment="Critical load at failure (N)")
    adhesion_failure_mode = Column(
        String(50), nullable=True, comment="Failure mode: cohesive, adhesive, interfacial, mixed"
    )
    adhesion_test_date = Column(
        DateTime(timezone=True), nullable=True, comment="Date adhesion test performed"
    )
    adhesion_notes = Column(Text, nullable=True, comment="Additional adhesion test notes")

    # =========================================================================
    # Optical Properties
    # =========================================================================
    refractive_index = Column(Float, nullable=True, comment="Refractive index at single wavelength")
    extinction_coefficient = Column(Float, nullable=True)
    refractive_index_spectrum = Column(JSONB, nullable=True, comment="n and k vs wavelength")
    optical_bandgap_ev = Column(Float, nullable=True, comment="Optical bandgap in eV")

    # =========================================================================
    # Roughness Characterization
    # =========================================================================
    roughness_ra_nm = Column(Float, nullable=True, comment="Average roughness (Ra)")
    roughness_rq_nm = Column(Float, nullable=True, comment="RMS roughness (Rq)")
    roughness_rms_nm = Column(Float, nullable=True, comment="Legacy RMS roughness")
    roughness_rz_nm = Column(Float, nullable=True, comment="Ten-point height (Rz)")
    roughness_measurement_method = Column(
        String(100), nullable=True, comment="Method: AFM, profilometer, optical"
    )

    # =========================================================================
    # Quality Metrics
    # =========================================================================
    conformality_score = Column(Float, nullable=True)
    selectivity_score = Column(Float, nullable=True)
    step_coverage_pct = Column(Float, nullable=True)
    defect_density_per_cm2 = Column(Float, nullable=True)

    # =========================================================================
    # Additional Film Properties
    # =========================================================================
    density_g_cm3 = Column(Float, nullable=True, comment="Film density in g/cm³")
    hardness_gpa = Column(Float, nullable=True, comment="Film hardness in GPa")
    resistivity_ohm_cm = Column(Float, nullable=True, comment="Film resistivity in Ω·cm")
    crystallinity_pct = Column(Float, nullable=True, comment="Degree of crystallinity %")
    grain_size_nm = Column(Float, nullable=True, comment="Average grain size in nm")

    # Composition (for MOCVD/alloys)
    composition = Column(JSONB, nullable=True)

    # VM predictions
    vm_predictions = Column(JSONB, nullable=True)

    # SPC snapshot
    spc_snapshot = Column(JSONB, nullable=True)

    # References
    report_uri = Column(String(500), nullable=True)
    raw_data_uri = Column(String(500), nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    run = relationship("CVDRun", back_populates="result")

    def __repr__(self):
        return f"<CVDResult run={self.cvd_run_id} thickness={self.thickness_mean_nm}nm>"


class CVDSPCSeries(Base):
    """SPC chart series for CVD parameters"""

    __tablename__ = "cvd_spc_series"
    __table_args__ = (Index("ix_cvd_spc_series_org", "organization_id"),)

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    org_id = Column("organization_id", UUID(as_uuid=True), nullable=False, index=True)

    name = Column(String(255), nullable=False)
    parameter = Column(String(100), nullable=False)
    # Tier-2 (deferred): make this NOT NULL with a backfill plan.
    # Tier-1 ondelete decision: SET NULL — keep the SPC series alive even if
    # the referenced process mode is retired.
    process_mode_id = Column(
        UUID(as_uuid=True), ForeignKey("cvd_process_modes.id", ondelete="SET NULL"), nullable=True
    )
    instrument_id = Column(UUID(as_uuid=True), nullable=True)

    # Control limits
    target = Column(Float, nullable=True)
    ucl = Column(Float, nullable=True)
    lcl = Column(Float, nullable=True)
    usl = Column(Float, nullable=True)
    lsl = Column(Float, nullable=True)

    # Statistics
    mean = Column(Float, nullable=True)
    std_dev = Column(Float, nullable=True)
    cp = Column(Float, nullable=True)
    cpk = Column(Float, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    points = relationship("CVDSPCPoint", back_populates="series", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<CVDSPCSeries {self.name} ({self.parameter})>"


class CVDSPCPoint(Base):
    """Individual SPC data point"""

    __tablename__ = "cvd_spc_points"
    __table_args__ = (
        Index("ix_cvd_spc_points_series", "series_id"),
        Index("ix_cvd_spc_points_ts", "ts"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    org_id = Column("organization_id", UUID(as_uuid=True), nullable=False, index=True)
    series_id = Column(
        UUID(as_uuid=True), ForeignKey("cvd_spc_series.id", ondelete="CASCADE"), nullable=False
    )
    cvd_run_id = Column(
        UUID(as_uuid=True), ForeignKey("cvd_runs.id", ondelete="SET NULL"), nullable=True
    )

    value = Column(Float, nullable=False)
    ts = Column(DateTime(timezone=True), nullable=False)
    violation = Column(Boolean, nullable=False, default=False)
    violation_rules = Column(JSONB, nullable=True)

    # Relationships
    series = relationship("CVDSPCSeries", back_populates="points")

    def __repr__(self):
        return (
            f"<CVDSPCPoint series={self.series_id} value={self.value} violation={self.violation}>"
        )


class CVDControlAction(Base):
    """Run-to-Run (R2R) control action records"""

    __tablename__ = "cvd_control_actions"
    __table_args__ = (
        Index("ix_cvd_control_actions_applied", "applied"),
        Index("ix_cvd_control_actions_org", "organization_id"),
        Index("ix_cvd_control_actions_recipe", "cvd_recipe_id"),
        Index("ix_cvd_control_actions_run", "run_id"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    org_id = Column("organization_id", UUID(as_uuid=True), nullable=False, index=True)
    run_id = Column(
        UUID(as_uuid=True),
        ForeignKey("cvd_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    cvd_recipe_id = Column(
        UUID(as_uuid=True),
        ForeignKey("cvd_recipes.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    # Control metadata
    controller_type = Column(String(50), nullable=False, comment="e.g., 'R2R_EWMA', 'MPC', 'PID'")
    action_type = Column(
        String(50), nullable=False, comment="e.g., 'adjust_temperature', 'adjust_time'"
    )

    # Measurement and target
    target_value = Column(Float, nullable=False)
    measured_value = Column(Float, nullable=False)
    error = Column(Float, nullable=False)

    # Control adjustment details
    adjustment = Column(JSONB, nullable=False, comment="Adjustment parameters with old/new values")

    # Application status
    applied = Column(Boolean, nullable=False, default=False)
    applied_at = Column(DateTime(timezone=True), nullable=True)
    applied_to_run_id = Column(
        UUID(as_uuid=True), nullable=True, comment="Run where adjustment was applied"
    )

    # Timestamps
    timestamp = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    run = relationship("CVDRun", foreign_keys=[run_id])
    recipe = relationship("CVDRecipe", foreign_keys=[cvd_recipe_id])

    def __repr__(self):
        return f"<CVDControlAction run={self.run_id} type={self.controller_type} applied={self.applied}>"

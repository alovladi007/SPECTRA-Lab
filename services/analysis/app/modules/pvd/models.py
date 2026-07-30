"""
PVD Module - SQLAlchemy ORM Models
Physical Vapor Deposition process tracking and analytics
"""

from datetime import datetime
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey,
    Text,
    Boolean,
    Enum as SQLEnum,
)
from sqlalchemy.orm import relationship
import enum

from services.shared.db.models import Base
from services.shared.db.types import UUIDCompat


class TimestampMixin:
    """Legacy timestamp mixin (naive datetime).

    Kept inline rather than reusing services.shared.db.models.TimestampMixin
    because the existing PVD tables in the database use naive DateTime
    columns. Aligning with the timezone-aware shared mixin is scoped for
    Phase 3 (schema audit) of docs/BUILD_PLAN.md.
    """

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class ToolType(str, enum.Enum):
    """PVD tool types"""

    SPUTTER_CLUSTER = "sputter_cluster"
    EBEAM_EVAPORATION = "ebeam_evaporation"
    ION_BEAM = "ion_beam"
    MAGNETRON_SPUTTER = "magnetron_sputter"
    REACTIVE_SPUTTER = "reactive_sputter"


class ChamberType(str, enum.Enum):
    """PVD chamber types"""

    METAL_SPUTTER = "metal_sputter"
    BARRIER = "barrier"
    CAP = "cap"
    DIELECTRIC = "dielectric"
    REACTIVE = "reactive"


class TargetStatus(str, enum.Enum):
    """Target installation status"""

    ACTIVE = "active"
    RETIRED = "retired"
    MAINTENANCE = "maintenance"


class RunStatus(str, enum.Enum):
    """PVD run status"""

    COMPLETED = "completed"
    ABORTED = "aborted"
    HOLD = "hold"
    RUNNING = "running"


class AdhesionResult(str, enum.Enum):
    """Adhesion test result"""

    PASS = "pass"
    FAIL = "fail"
    NOT_TESTED = "not_tested"


class PVDTool(Base, TimestampMixin):
    """PVD Tool (e.g., Applied Materials Endura)"""

    __tablename__ = "pvd_tools"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    oem = Column(String(100), nullable=False)  # e.g., "Applied Materials"
    model = Column(String(100), nullable=False)  # e.g., "Endura"
    location = Column(String(100), nullable=True)  # e.g., "Fab 12, Bay 3"
    tool_type = Column(SQLEnum(ToolType), nullable=False)
    notes = Column(Text, nullable=True)

    # Relationships
    chambers = relationship("PVDChamber", back_populates="tool", cascade="all, delete-orphan")
    runs = relationship("PVDRun", back_populates="tool")

    def __repr__(self):
        return f"<PVDTool(name='{self.name}', oem='{self.oem}', model='{self.model}')>"


class PVDChamber(Base, TimestampMixin):
    """PVD Processing Chamber within a tool"""

    __tablename__ = "pvd_chambers"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True, index=True)
    tool_id = Column(Integer, ForeignKey("pvd_tools.id"), nullable=False, index=True)
    name = Column(String(100), nullable=False, index=True)  # e.g., "Chamber A"
    chamber_type = Column(SQLEnum(ChamberType), nullable=False)
    base_pressure_spec = Column(Float, nullable=True)  # Base pressure in mTorr
    max_power_kw = Column(Float, nullable=True)  # Maximum power in kW
    notes = Column(Text, nullable=True)

    # Relationships
    tool = relationship("PVDTool", back_populates="chambers")
    targets = relationship("PVDTarget", back_populates="chamber", cascade="all, delete-orphan")
    recipes = relationship("PVDRecipe", back_populates="chamber")
    runs = relationship("PVDRun", back_populates="chamber")
    spc_configs = relationship("PVDSPCConfig", back_populates="chamber")

    def __repr__(self):
        return f"<PVDChamber(name='{self.name}', type='{self.chamber_type}')>"


class PVDTarget(Base, TimestampMixin):
    """Sputter Target or Evaporation Source"""

    __tablename__ = "pvd_targets"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True, index=True)
    chamber_id = Column(Integer, ForeignKey("pvd_chambers.id"), nullable=False, index=True)
    material = Column(String(100), nullable=False)  # e.g., "AlCu", "TiN", "Ta"
    target_id = Column(String(100), nullable=False)  # Serial number or identifier
    installation_date = Column(DateTime, nullable=True)
    lifetime_wafer_count = Column(Integer, default=0)
    status = Column(SQLEnum(TargetStatus), default=TargetStatus.ACTIVE)
    notes = Column(Text, nullable=True)

    # Relationships
    chamber = relationship("PVDChamber", back_populates="targets")

    def __repr__(self):
        return f"<PVDTarget(material='{self.material}', target_id='{self.target_id}')>"


class PVDRecipe(Base, TimestampMixin):
    """PVD Process Recipe"""

    __tablename__ = "pvd_recipes"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True, index=True)
    chamber_id = Column(Integer, ForeignKey("pvd_chambers.id"), nullable=False, index=True)
    name = Column(String(200), nullable=False, index=True)
    description = Column(Text, nullable=True)
    film_name = Column(String(100), nullable=False)  # e.g., "AlCu barrier"
    layer_name = Column(String(100), nullable=True)  # e.g., "M1", "via1"

    # Key recipe parameters (nominal/target values)
    power_w = Column(Float, nullable=True)  # Power in Watts
    pressure_mtorr = Column(Float, nullable=True)  # Pressure in mTorr
    argon_flow_sccm = Column(Float, nullable=True)  # Argon flow in sccm
    reactive_gas_flow_sccm = Column(Float, nullable=True)  # N2, O2, etc.
    bias_voltage_v = Column(Float, nullable=True)  # Substrate bias in Volts
    substrate_temp_c = Column(Float, nullable=True)  # Temperature in Celsius
    rotation_speed_rpm = Column(Float, nullable=True)  # Substrate rotation

    # Expected outcomes
    nominal_thickness_nm = Column(Float, nullable=True)  # Target thickness
    nominal_rate_nm_per_min = Column(Float, nullable=True)  # Expected dep rate
    nominal_time_s = Column(Float, nullable=True)  # Expected process time

    # Relationships
    chamber = relationship("PVDChamber", back_populates="recipes")
    runs = relationship("PVDRun", back_populates="recipe")

    def __repr__(self):
        return f"<PVDRecipe(name='{self.name}', film='{self.film_name}')>"


class PVDRun(Base, TimestampMixin):
    """PVD Process Run"""

    __tablename__ = "pvd_runs"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True, index=True)
    tool_id = Column(Integer, ForeignKey("pvd_tools.id"), nullable=False, index=True)
    chamber_id = Column(Integer, ForeignKey("pvd_chambers.id"), nullable=False, index=True)
    recipe_id = Column(Integer, ForeignKey("pvd_recipes.id"), nullable=False, index=True)

    # Run identification
    lot_id = Column(String(100), nullable=False, index=True)
    wafer_count = Column(Integer, nullable=False)
    product_name = Column(String(100), nullable=True)
    device_layer = Column(String(100), nullable=True)

    # Timing
    start_time = Column(DateTime, nullable=False, default=datetime.utcnow)
    end_time = Column(DateTime, nullable=True)

    # Personnel and status
    operator_id = Column(String(100), nullable=True)
    status = Column(SQLEnum(RunStatus), nullable=False, default=RunStatus.RUNNING)
    notes = Column(Text, nullable=True)

    # Relationships
    tool = relationship("PVDTool", back_populates="runs")
    chamber = relationship("PVDChamber", back_populates="runs")
    recipe = relationship("PVDRecipe", back_populates="runs")
    steps = relationship("PVDRunStep", back_populates="run", cascade="all, delete-orphan")
    measurements = relationship(
        "PVDFilmMeasurement", back_populates="run", cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<PVDRun(lot_id='{self.lot_id}', status='{self.status}')>"


class PVDRunStep(Base, TimestampMixin):
    """Individual step within a PVD run"""

    __tablename__ = "pvd_run_steps"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("pvd_runs.id"), nullable=False, index=True)
    step_index = Column(Integer, nullable=False)  # Order within run
    step_name = Column(String(100), nullable=False)  # e.g., "preclean", "main_sputter"

    # Step parameters
    time_s = Column(Float, nullable=True)
    power_w = Column(Float, nullable=True)
    pressure_mtorr = Column(Float, nullable=True)
    argon_flow_sccm = Column(Float, nullable=True)
    reactive_gas_flow_sccm = Column(Float, nullable=True)
    bias_voltage_v = Column(Float, nullable=True)
    substrate_temp_c = Column(Float, nullable=True)

    # Additional metadata
    endpoint_detected = Column(Boolean, default=False)
    notes = Column(Text, nullable=True)

    # Relationships
    run = relationship("PVDRun", back_populates="steps")

    def __repr__(self):
        return (
            f"<PVDRunStep(run_id={self.run_id}, step={self.step_index}, name='{self.step_name}')>"
        )


class PVDFilmMeasurement(Base, TimestampMixin):
    """Post-deposition film measurements"""

    __tablename__ = "pvd_film_measurements"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("pvd_runs.id"), nullable=False, index=True)
    wafer_id = Column(String(100), nullable=False)  # Wafer identifier
    site_id = Column(String(50), nullable=False)  # Measurement site identifier

    # Site location (polar coordinates common in wafer metrology)
    radius_mm = Column(Float, nullable=True)  # Distance from wafer center
    theta_deg = Column(Float, nullable=True)  # Angle in degrees

    # Film properties
    thickness_nm = Column(Float, nullable=True)
    sheet_res_ohm_per_sq = Column(Float, nullable=True)  # Sheet resistance
    stress_mpa = Column(Float, nullable=True)  # Film stress in MPa (+ tensile, - compressive)
    defect_density_per_cm2 = Column(Float, nullable=True)

    # Adhesion results
    adhesion_result = Column(SQLEnum(AdhesionResult), default=AdhesionResult.NOT_TESTED)
    adhesion_value_n_per_cm = Column(Float, nullable=True)  # Peel test value if available

    # Measurement metadata
    measurement_tool = Column(String(100), nullable=True)  # Which metrology tool was used
    measurement_time = Column(DateTime, nullable=True)

    # Relationships
    run = relationship("PVDRun", back_populates="measurements")

    def __repr__(self):
        return f"<PVDFilmMeasurement(run_id={self.run_id}, wafer='{self.wafer_id}', site='{self.site_id}')>"


class PVDSPCConfig(Base, TimestampMixin):
    """SPC configuration for PVD metrics"""

    __tablename__ = "pvd_spc_configs"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True, index=True)
    tool_id = Column(Integer, ForeignKey("pvd_tools.id"), nullable=False, index=True)
    chamber_id = Column(Integer, ForeignKey("pvd_chambers.id"), nullable=False, index=True)
    metric_name = Column(
        String(100), nullable=False, index=True
    )  # e.g., "thickness_nm", "stress_mpa"

    # Control limits
    lcl = Column(Float, nullable=False)  # Lower Control Limit
    ucl = Column(Float, nullable=False)  # Upper Control Limit
    target = Column(Float, nullable=False)  # Target/center line

    # Warning limits (typically 2-sigma)
    warning_limit_low = Column(Float, nullable=True)
    warning_limit_high = Column(Float, nullable=True)

    # Specification limits (optional)
    lsl = Column(Float, nullable=True)  # Lower Spec Limit
    usl = Column(Float, nullable=True)  # Upper Spec Limit

    # Configuration
    window_size = Column(Integer, default=50)  # Number of runs to monitor
    ruleset = Column(String(100), default="western_electric_basic")
    # Soft-delete flag the services layer has always used (create/list/
    # deactivate) — the column was missing from the model/schema, so every
    # SPC-config endpoint 500'd (audit finding; migration 0023 adds it).
    is_active = Column(Boolean, default=True, nullable=False)

    # Relationships
    tool = relationship("PVDTool")
    chamber = relationship("PVDChamber", back_populates="spc_configs")

    def __repr__(self):
        return f"<PVDSPCConfig(metric='{self.metric_name}', chamber_id={self.chamber_id})>"

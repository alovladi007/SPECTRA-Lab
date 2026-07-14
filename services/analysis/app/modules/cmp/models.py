"""
CMP Module - SQLAlchemy ORM Models
Complete data models for Chemical Mechanical Planarization process analytics
"""

from datetime import datetime
import enum

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey,
    Boolean,
    Enum as SQLEnum,
    Text,
    JSON,
    Index,
)
from sqlalchemy.orm import relationship

from services.shared.db.models import Base
from services.shared.db.types import UUIDCompat


class TimestampMixin:
    """Legacy timestamp mixin (naive datetime).

    Kept inline rather than reusing services.shared.db.models.TimestampMixin
    because the existing CMP tables in the database use naive DateTime
    columns. Aligning with the timezone-aware shared mixin is scoped for
    Phase 3 (schema audit) of docs/BUILD_PLAN.md.
    """

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


# ============================================================================
# Enums
# ============================================================================


class ToolType(str, enum.Enum):
    """CMP tool types"""

    POLISHER = "polisher"
    CLEANER = "cleaner"
    POLISHER_CLEANER_CLUSTER = "polisher_cleaner_cluster"


class PlatenRole(str, enum.Enum):
    """Platen role in CMP process"""

    BULK = "bulk"
    BUFF = "buff"
    BARRIER = "barrier"
    TOUCH_POLISH = "touch_polish"


class CarrierType(str, enum.Enum):
    """Head carrier type"""

    MULTI_ZONE = "multi_zone"
    SINGLE_ZONE = "single_zone"
    EDGE_ONLY = "edge_only"


class ZoneType(str, enum.Enum):
    """Zone type within CMP head"""

    CENTER = "center"
    MIDDLE = "middle"
    EDGE = "edge"
    RETAINING_RING = "retaining_ring"


class SlurryType(str, enum.Enum):
    """CMP slurry types"""

    OXIDE = "oxide"
    METAL = "metal"
    BARRIER = "barrier"
    POLY = "poly"
    STI = "sti"


class PadType(str, enum.Enum):
    """CMP pad types"""

    HARD = "hard"
    SOFT = "soft"
    SUBPAD = "subpad"
    COMPOSITE = "composite"


class LayerType(str, enum.Enum):
    """Device layer types for CMP"""

    ILD = "ILD"  # Inter-Layer Dielectric
    STI = "STI"  # Shallow Trench Isolation
    PMD = "PMD"  # Pre-Metal Dielectric
    IMD = "IMD"  # Inter-Metal Dielectric
    CU_BULK = "Cu_bulk"
    CU_BARRIER = "Cu_barrier"
    W_BULK = "W_bulk"
    W_BARRIER = "W_barrier"
    POLY = "poly"


class RunStatus(str, enum.Enum):
    """CMP run status"""

    COMPLETED = "completed"
    ABORTED = "aborted"
    HOLD = "hold"
    IN_PROGRESS = "in_progress"


class DefectBin(str, enum.Enum):
    """Defect classification bins"""

    GOOD = "good"
    MARGINAL = "marginal"
    BAD = "bad"
    UNKNOWN = "unknown"


class FdcSignalType(str, enum.Enum):
    """FDC signal types"""

    FRICTION = "friction"
    MOTOR_CURRENT = "motor_current"
    PAD_TEMPERATURE = "pad_temperature"
    SLURRY_FLOW = "slurry_flow"
    DOWNFORCE = "downforce"
    VIBRATION = "vibration"


# ============================================================================
# Equipment Models
# ============================================================================


class CMPTool(Base, TimestampMixin):
    """CMP polishing tool"""

    __tablename__ = "cmp_tools"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    oem = Column(String(100), nullable=False)  # e.g., "Applied Materials"
    model = Column(String(100), nullable=False)  # e.g., "Reflexion LK"
    location = Column(String(100))  # fab location, bay
    tool_type = Column(SQLEnum(ToolType), nullable=False)
    installation_date = Column(DateTime)
    is_active = Column(Boolean, default=True, nullable=False)
    notes = Column(Text)

    # Relationships
    platens = relationship("CMPPlaten", back_populates="tool", cascade="all, delete-orphan")
    heads = relationship("CMPHead", back_populates="tool", cascade="all, delete-orphan")
    recipes = relationship("CMPRecipe", back_populates="tool")
    runs = relationship("CMPRun", back_populates="tool")

    __table_args__ = (Index("idx_cmp_tool_name_location", "name", "location"),)


class CMPPlaten(Base, TimestampMixin):
    """CMP platen/table"""

    __tablename__ = "cmp_platens"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("cmp_tools.id"), nullable=False, index=True)
    name = Column(String(100), nullable=False)  # e.g., "P1", "P2"
    diameter_mm = Column(Float)
    max_speed_rpm = Column(Float)
    platen_role = Column(SQLEnum(PlatenRole), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)

    # Relationships
    tool = relationship("CMPTool", back_populates="platens")
    recipes = relationship("CMPRecipe", back_populates="platen")
    runs = relationship("CMPRun", back_populates="platen")
    pads = relationship("CMPPad", back_populates="platen")

    __table_args__ = (Index("idx_cmp_platen_tool_name", "tool_id", "name"),)


class CMPHead(Base, TimestampMixin):
    """CMP polishing head/carrier"""

    __tablename__ = "cmp_heads"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("cmp_tools.id"), nullable=False, index=True)
    name = Column(String(100), nullable=False)  # e.g., "H1", "H2"
    carrier_type = Column(SQLEnum(CarrierType), nullable=False)
    wafer_diameter_mm = Column(Float, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)

    # Relationships
    tool = relationship("CMPTool", back_populates="heads")
    zones = relationship("CMPHeadZone", back_populates="head", cascade="all, delete-orphan")
    recipes = relationship("CMPRecipe", back_populates="head")
    runs = relationship("CMPRun", back_populates="head")

    __table_args__ = (Index("idx_cmp_head_tool_name", "tool_id", "name"),)


class CMPHeadZone(Base, TimestampMixin):
    """Pressure zone within a CMP head"""

    __tablename__ = "cmp_head_zones"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    head_id = Column(Integer, ForeignKey("cmp_heads.id"), nullable=False, index=True)
    zone_index = Column(Integer, nullable=False)  # 0, 1, 2, ...
    zone_type = Column(SQLEnum(ZoneType), nullable=False)
    area_fraction = Column(Float)  # Fraction of wafer area (0..1)
    radius_inner_mm = Column(Float)
    radius_outer_mm = Column(Float)

    # Relationships
    head = relationship("CMPHead", back_populates="zones")
    recipe_params = relationship("CMPRecipeZoneParam", back_populates="zone")

    __table_args__ = (Index("idx_cmp_zone_head_index", "head_id", "zone_index"),)


# ============================================================================
# Consumables Models
# ============================================================================


class CMPSlurry(Base, TimestampMixin):
    """CMP slurry/chemical"""

    __tablename__ = "cmp_slurries"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    slurry_type = Column(SQLEnum(SlurryType), nullable=False)
    abrasive_type = Column(String(100))  # e.g., "silica", "ceria", "alumina"
    oxidizer_type = Column(String(100))  # e.g., "H2O2", "KIO3"
    pH = Column(Float)
    vendor = Column(String(100))
    lot_id = Column(String(100))
    manufacture_date = Column(DateTime)
    expiration_date = Column(DateTime)
    nominal_flow_sccm = Column(Float)
    storage_temp_c = Column(Float)
    is_active = Column(Boolean, default=True, nullable=False)
    notes = Column(Text)

    # Relationships
    runs = relationship("CMPRun", back_populates="slurry")
    usage_records = relationship("CMPConsumableUsage", back_populates="slurry")


class CMPPad(Base, TimestampMixin):
    """CMP polishing pad"""

    __tablename__ = "cmp_pads"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    pad_type = Column(SQLEnum(PadType), nullable=False)
    vendor = Column(String(100))
    product_name = Column(String(100))
    groove_pattern = Column(String(100))  # e.g., "concentric", "XY", "perforated"
    hardness_shore_d = Column(Float)
    thickness_mm = Column(Float)

    # Installation tracking
    installed_on_platen_id = Column(Integer, ForeignKey("cmp_platens.id"), index=True)
    installation_date = Column(DateTime)
    removal_date = Column(DateTime)
    total_wafer_count = Column(Integer, default=0)

    # Wear tracking
    measured_thickness_mm = Column(Float)  # Current thickness
    roughness_um = Column(Float)  # Surface roughness

    is_active = Column(Boolean, default=True, nullable=False)
    notes = Column(Text)

    # Relationships
    platen = relationship("CMPPlaten", back_populates="pads")
    runs = relationship("CMPRun", back_populates="pad")
    usage_records = relationship("CMPConsumableUsage", back_populates="pad")


class CMPConditioner(Base, TimestampMixin):
    """CMP pad conditioner"""

    __tablename__ = "cmp_conditioners"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    name = Column(String(100), unique=True, nullable=False, index=True)
    disk_type = Column(String(100))  # e.g., "CVD diamond", "brazed diamond"
    grit_size = Column(String(50))  # e.g., "100/120 mesh"
    vendor = Column(String(100))

    # Installation tracking
    installed_on_platen_id = Column(Integer, ForeignKey("cmp_platens.id"), index=True)
    installation_date = Column(DateTime)
    removal_date = Column(DateTime)
    total_conditioning_time_min = Column(Float, default=0.0)

    is_active = Column(Boolean, default=True, nullable=False)
    notes = Column(Text)

    # Relationships
    runs = relationship("CMPRun", back_populates="conditioner")
    usage_records = relationship("CMPConsumableUsage", back_populates="conditioner")


class CMPConsumableUsage(Base, TimestampMixin):
    """Track consumable usage per run"""

    __tablename__ = "cmp_consumable_usage"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("cmp_runs.id"), nullable=False, index=True)
    pad_id = Column(Integer, ForeignKey("cmp_pads.id"), index=True)
    slurry_id = Column(Integer, ForeignKey("cmp_slurries.id"), index=True)
    conditioner_id = Column(Integer, ForeignKey("cmp_conditioners.id"), index=True)

    wafer_count = Column(Integer)
    total_polish_time_s = Column(Float)
    total_condition_time_s = Column(Float)
    slurry_volume_ml = Column(Float)

    # Relationships
    run = relationship("CMPRun", back_populates="consumable_usage")
    pad = relationship("CMPPad", back_populates="usage_records")
    slurry = relationship("CMPSlurry", back_populates="usage_records")
    conditioner = relationship("CMPConditioner", back_populates="usage_records")


# ============================================================================
# Recipe Models
# ============================================================================


class CMPRecipe(Base, TimestampMixin):
    """CMP process recipe"""

    __tablename__ = "cmp_recipes"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("cmp_tools.id"), nullable=False, index=True)
    platen_id = Column(Integer, ForeignKey("cmp_platens.id"), nullable=False, index=True)
    head_id = Column(Integer, ForeignKey("cmp_heads.id"), nullable=False, index=True)

    name = Column(String(200), nullable=False, index=True)
    layer_type = Column(SQLEnum(LayerType), nullable=False)
    description = Column(Text)

    # Global recipe parameters
    total_polish_time_s = Column(Float, nullable=False)
    target_removal_nm = Column(Float)
    clean_sequence = Column(Text)  # Description of post-CMP cleaning

    # Default consumables (can be overridden per run)
    default_slurry_id = Column(Integer, ForeignKey("cmp_slurries.id"))
    default_pad_id = Column(Integer, ForeignKey("cmp_pads.id"))

    is_active = Column(Boolean, default=True, nullable=False)
    version = Column(String(50))

    # Relationships
    tool = relationship("CMPTool", back_populates="recipes")
    platen = relationship("CMPPlaten", back_populates="recipes")
    head = relationship("CMPHead", back_populates="recipes")
    zone_params = relationship(
        "CMPRecipeZoneParam", back_populates="recipe", cascade="all, delete-orphan"
    )
    runs = relationship("CMPRun", back_populates="recipe")

    __table_args__ = (
        Index("idx_cmp_recipe_tool_platen_layer", "tool_id", "platen_id", "layer_type"),
    )


class CMPRecipeZoneParam(Base, TimestampMixin):
    """Zone-specific parameters within a recipe"""

    __tablename__ = "cmp_recipe_zone_params"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    recipe_id = Column(Integer, ForeignKey("cmp_recipes.id"), nullable=False, index=True)
    zone_id = Column(Integer, ForeignKey("cmp_head_zones.id"), nullable=False)

    pressure_psi = Column(Float, nullable=False)
    head_speed_rpm = Column(Float)
    platen_speed_rpm = Column(Float)
    slurry_flow_sccm = Column(Float)
    friction_target = Column(Float)  # Target friction in arbitrary units

    # Relationships
    recipe = relationship("CMPRecipe", back_populates="zone_params")
    zone = relationship("CMPHeadZone", back_populates="recipe_params")

    __table_args__ = (Index("idx_cmp_zone_param_recipe", "recipe_id", "zone_id"),)


# ============================================================================
# Run Models
# ============================================================================


class CMPRun(Base, TimestampMixin):
    """CMP process run"""

    __tablename__ = "cmp_runs"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("cmp_tools.id"), nullable=False, index=True)
    platen_id = Column(Integer, ForeignKey("cmp_platens.id"), nullable=False, index=True)
    head_id = Column(Integer, ForeignKey("cmp_heads.id"), nullable=False, index=True)
    recipe_id = Column(Integer, ForeignKey("cmp_recipes.id"), index=True)

    # Lot/product info
    lot_id = Column(String(100), nullable=False, index=True)
    product_name = Column(String(200))
    device_layer = Column(String(100))
    wafer_count = Column(Integer, nullable=False)

    # Timing
    start_time = Column(DateTime, nullable=False, index=True)
    end_time = Column(DateTime)

    # Operator & status
    operator_id = Column(String(100))
    status = Column(SQLEnum(RunStatus), nullable=False, default=RunStatus.COMPLETED)
    notes = Column(Text)

    # Consumables used (actual, may differ from recipe defaults)
    pad_id = Column(Integer, ForeignKey("cmp_pads.id"), index=True)
    slurry_id = Column(Integer, ForeignKey("cmp_slurries.id"), index=True)
    conditioner_id = Column(Integer, ForeignKey("cmp_conditioners.id"), index=True)

    # Aggregated metrics (computed from wafers)
    mean_removal_nm = Column(Float)
    std_removal_nm = Column(Float)
    mean_wiwnu_percent = Column(Float)
    mean_dishing_nm = Column(Float)
    mean_erosion_nm = Column(Float)
    total_defect_count = Column(Integer)

    # Relationships
    tool = relationship("CMPTool", back_populates="runs")
    platen = relationship("CMPPlaten", back_populates="runs")
    head = relationship("CMPHead", back_populates="runs")
    recipe = relationship("CMPRecipe", back_populates="runs")
    pad = relationship("CMPPad", back_populates="runs")
    slurry = relationship("CMPSlurry", back_populates="runs")
    conditioner = relationship("CMPConditioner", back_populates="runs")

    wafers = relationship("CMPRunWafer", back_populates="run", cascade="all, delete-orphan")
    fdc_traces = relationship("CMPFdcTrace", back_populates="run", cascade="all, delete-orphan")
    consumable_usage = relationship(
        "CMPConsumableUsage", back_populates="run", cascade="all, delete-orphan"
    )
    doe_runs = relationship("CMPDoeRun", back_populates="run")

    __table_args__ = (
        Index("idx_cmp_run_lot_time", "lot_id", "start_time"),
        Index("idx_cmp_run_tool_platen_time", "tool_id", "platen_id", "start_time"),
    )


class CMPRunWafer(Base, TimestampMixin):
    """Per-wafer results for a CMP run"""

    __tablename__ = "cmp_run_wafers"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("cmp_runs.id"), nullable=False, index=True)
    wafer_id = Column(String(100), nullable=False)
    slot_number = Column(Integer)

    # Thickness metrics
    pre_thickness_mean_nm = Column(Float)
    post_thickness_mean_nm = Column(Float)
    removal_nm = Column(Float)

    # Uniformity metrics
    wiwnu_percent = Column(Float)  # Within-Wafer Non-Uniformity
    wtw_variation_percent = Column(Float)  # Wafer-to-Wafer (if applicable)

    # Planarization metrics
    dishing_nm = Column(Float)
    erosion_nm = Column(Float)

    # Defect metrics
    scratch_count = Column(Integer, default=0)
    particle_count_per_cm2 = Column(Float, default=0.0)
    defect_bin = Column(SQLEnum(DefectBin), default=DefectBin.UNKNOWN)

    # Relationships
    run = relationship("CMPRun", back_populates="wafers")
    site_measurements = relationship(
        "CMPRunSiteMeasurement", back_populates="wafer", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("idx_cmp_wafer_run_id", "run_id", "wafer_id"),)


class CMPRunSiteMeasurement(Base, TimestampMixin):
    """Per-site metrology measurements"""

    __tablename__ = "cmp_run_site_measurements"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    run_wafer_id = Column(Integer, ForeignKey("cmp_run_wafers.id"), nullable=False, index=True)
    site_id = Column(String(50), nullable=False)  # e.g., "C", "N", "E", "S", "W", "NE", etc.

    # Polar coordinates
    radius_mm = Column(Float)
    theta_deg = Column(Float)

    # Thickness measurements
    pre_thickness_nm = Column(Float)
    post_thickness_nm = Column(Float)
    removal_nm = Column(Float)

    # Topography
    topography_nm = Column(Float)  # Remaining height variation vs reference
    local_dishing_nm = Column(Float)
    local_erosion_nm = Column(Float)

    # Metrology tool info
    measurement_tool = Column(String(100))
    measurement_time = Column(DateTime)

    # Relationships
    wafer = relationship("CMPRunWafer", back_populates="site_measurements")

    __table_args__ = (Index("idx_cmp_site_wafer_site", "run_wafer_id", "site_id"),)


# ============================================================================
# FDC & Timeseries Models
# ============================================================================


class CMPFdcTrace(Base, TimestampMixin):
    """In-situ FDC (Fault Detection & Classification) traces"""

    __tablename__ = "cmp_fdc_traces"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("cmp_runs.id"), nullable=False, index=True)
    wafer_id = Column(String(100))  # Nullable if trace is for entire run

    signal_type = Column(SQLEnum(FdcSignalType), nullable=False)
    sample_rate_hz = Column(Float, nullable=False)
    duration_s = Column(Float, nullable=False)

    # Data storage
    data_path = Column(String(500))  # Path to compressed numpy array file
    data_json = Column(JSON)  # Downsampled data for quick access (optional)

    # Computed statistics
    mean_value = Column(Float)
    std_value = Column(Float)
    min_value = Column(Float)
    max_value = Column(Float)

    # Relationships
    run = relationship("CMPRun", back_populates="fdc_traces")

    __table_args__ = (Index("idx_cmp_fdc_run_signal", "run_id", "signal_type"),)


# ============================================================================
# DOE Models
# ============================================================================


class CMPDoePlan(Base, TimestampMixin):
    """Design of Experiments plan"""

    __tablename__ = "cmp_doe_plans"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    name = Column(String(200), nullable=False, unique=True, index=True)
    layer_type = Column(SQLEnum(LayerType), nullable=False)
    design_type = Column(String(100), nullable=False)  # e.g., "full_factorial", "central_composite"

    # Factor definitions (JSON)
    factors_json = Column(JSON, nullable=False)
    # Example: {"pressure_psi": [2, 3, 4], "platen_speed_rpm": [40, 60], ...}

    description = Column(Text)
    created_by = Column(String(100))
    is_active = Column(Boolean, default=True, nullable=False)

    # Relationships
    doe_runs = relationship("CMPDoeRun", back_populates="doe_plan", cascade="all, delete-orphan")
    response_models = relationship("CMPResponseSurfaceModel", back_populates="doe_plan")


class CMPDoeRun(Base, TimestampMixin):
    """Individual run within a DOE plan"""

    __tablename__ = "cmp_doe_runs"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    doe_plan_id = Column(Integer, ForeignKey("cmp_doe_plans.id"), nullable=False, index=True)
    run_id = Column(Integer, ForeignKey("cmp_runs.id"), index=True)  # Linked after execution

    # Factor settings for this DOE point
    factor_settings_json = Column(JSON, nullable=False)
    # Example: {"pressure_psi": 3.0, "platen_speed_rpm": 60, "slurry_flow_sccm": 150}

    # Explicit numeric fields for easy querying
    pressure_psi = Column(Float)
    platen_speed_rpm = Column(Float)
    head_speed_rpm = Column(Float)
    slurry_flow_sccm = Column(Float)
    polish_time_s = Column(Float)

    # Response variables (filled after run completion)
    removal_nm = Column(Float)
    wiwnu_percent = Column(Float)
    dishing_nm = Column(Float)
    erosion_nm = Column(Float)
    defects_count = Column(Integer)

    # Relationships
    doe_plan = relationship("CMPDoePlan", back_populates="doe_runs")
    run = relationship("CMPRun", back_populates="doe_runs")

    __table_args__ = (Index("idx_cmp_doe_run_plan", "doe_plan_id", "run_id"),)


# ============================================================================
# Modeling Entities
# ============================================================================


class CMPPrestonModel(Base, TimestampMixin):
    """Fitted Preston equation model: MRR = k * P * V"""

    __tablename__ = "cmp_preston_models"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("cmp_tools.id"), nullable=False, index=True)
    platen_id = Column(Integer, ForeignKey("cmp_platens.id"), nullable=False, index=True)
    layer_type = Column(SQLEnum(LayerType), nullable=False)
    pad_id = Column(Integer, ForeignKey("cmp_pads.id"))  # Optional: specific to a pad

    # Fitted parameters
    k_coeff = Column(Float, nullable=False)  # Preston coefficient
    intercept = Column(Float, default=0.0)

    # Extended model terms (optional)
    flow_coeff = Column(Float)  # Coefficient for slurry flow
    pad_age_coeff = Column(Float)  # Coefficient for pad age

    # Fit quality metrics
    rmse = Column(Float)
    r2 = Column(Float)
    mae = Column(Float)

    # Metadata
    fit_date = Column(DateTime, nullable=False)
    n_samples = Column(Integer, nullable=False)
    features_used = Column(JSON)  # List of features used in fit

    is_active = Column(Boolean, default=True, nullable=False)
    notes = Column(Text)

    __table_args__ = (
        Index("idx_cmp_preston_tool_platen_layer", "tool_id", "platen_id", "layer_type"),
    )


class CMPResponseSurfaceModel(Base, TimestampMixin):
    """Response surface model from DOE"""

    __tablename__ = "cmp_response_surface_models"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    doe_plan_id = Column(Integer, ForeignKey("cmp_doe_plans.id"), nullable=False, index=True)

    model_type = Column(String(50), nullable=False)  # e.g., "linear", "rf", "gbm"
    target_metric = Column(String(100), nullable=False)  # e.g., "removal_nm", "wiwnu_percent"

    # Model storage
    model_path = Column(String(500), nullable=False)  # Path to joblib file
    features_json = Column(JSON, nullable=False)  # List of feature names

    # Training metrics
    r2_train = Column(Float)
    r2_val = Column(Float)
    mae_train = Column(Float)
    mae_val = Column(Float)
    rmse_train = Column(Float)
    rmse_val = Column(Float)

    # Metadata
    train_date = Column(DateTime, nullable=False)
    n_samples_train = Column(Integer)
    n_samples_val = Column(Integer)

    is_active = Column(Boolean, default=True, nullable=False)
    notes = Column(Text)

    # Relationships
    doe_plan = relationship("CMPDoePlan", back_populates="response_models")

    __table_args__ = (Index("idx_cmp_rsm_doe_metric", "doe_plan_id", "target_metric"),)


# ============================================================================
# SPC Configuration
# ============================================================================


class CMPSPCConfig(Base, TimestampMixin):
    """Statistical Process Control configuration"""

    __tablename__ = "cmp_spc_configs"
    # Tenant scoping (Phase 2.2a, migration 0019): stamped by the column
    # DEFAULT from the session GUC under get_tenant_db; RLS enforces
    # isolation. Nullable so legacy/SQLite paths keep working — NULL rows
    # are visible only to admin-tenancy sessions.
    organization_id = Column(UUIDCompat(), index=True, nullable=True)

    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("cmp_tools.id"), nullable=False, index=True)
    platen_id = Column(Integer, ForeignKey("cmp_platens.id"), nullable=False, index=True)
    metric_name = Column(String(100), nullable=False)  # e.g., "removal_nm", "wiwnu_percent"
    layer_type = Column(SQLEnum(LayerType), nullable=False)

    # Control limits
    target_value = Column(Float)
    ucl = Column(Float)  # Upper Control Limit
    lcl = Column(Float)  # Lower Control Limit
    warning_high = Column(Float)  # Upper Warning Limit
    warning_low = Column(Float)  # Lower Warning Limit

    # SPC parameters
    window_size = Column(Integer, default=50, nullable=False)
    ruleset = Column(String(100), default="western_electric_basic")

    is_active = Column(Boolean, default=True, nullable=False)

    __table_args__ = (
        Index(
            "idx_cmp_spc_tool_platen_layer_metric",
            "tool_id",
            "platen_id",
            "layer_type",
            "metric_name",
        ),
    )

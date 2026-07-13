"""Simulation persistence models (audit trail, batch jobs, KPIs, SPC, maintenance).

Phase 2.1: this file used to define its own ``declarative_base()`` island —
and was in fact UNIMPORTABLE since inception: two tables declared a column
literally named ``metadata``, which SQLAlchemy's Declarative API reserves, so
``from .models import …`` raised InvalidRequestError. Because the import was
lazy (inside save_simulation) and the router swallowed exceptions, every
simulation "persist" silently failed and the API served in-memory fallbacks.

Now: canonical shared Base (audited sessions, one metadata), cross-dialect
column types (UUIDCompat / JSON-with-JSONB-variant instead of PG-only
ARRAY/JSONB so SQLite test fixtures work), ``custom_metadata`` instead of the
reserved name, and ``organization_id`` on every table (tenant_isolation RLS
in migration 0017).
"""

import uuid

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from services.shared.db.base import Base
from services.shared.db.types import UUIDCompat

_JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")


class SimulationAudit(Base):
    """Audit trail for all simulation runs"""

    __tablename__ = "simulation_audit"

    id = Column(Integer, primary_key=True)
    organization_id = Column(UUIDCompat(), nullable=True, index=True)
    simulation_id = Column(UUIDCompat(), unique=True, default=uuid.uuid4)
    run_id = Column(String(100))
    recipe_id = Column(String(100))
    simulation_type = Column(String(50), nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True))

    user_id = Column(String(100))
    user_email = Column(String(255))

    parameters = Column(_JSON_TYPE, nullable=False)
    results = Column(_JSON_TYPE)

    status = Column(String(20), default="pending")
    execution_time_ms = Column(Integer)
    memory_mb = Column(Float)

    error_message = Column(Text)
    error_traceback = Column(Text)
    custom_metadata = Column(_JSON_TYPE)
    tags = Column(_JSON_TYPE)

    git_commit = Column(String(40))
    module_version = Column(String(20))

    def __repr__(self):
        return f"<SimulationAudit(id={self.simulation_id}, type={self.simulation_type}, status={self.status})>"


class BatchJob(Base):
    """Batch job management for multiple simulations"""

    __tablename__ = "batch_jobs"

    id = Column(Integer, primary_key=True)
    organization_id = Column(UUIDCompat(), nullable=True, index=True)
    job_id = Column(UUIDCompat(), unique=True, default=uuid.uuid4)
    job_name = Column(String(255))

    simulation_type = Column(String(50), nullable=False)
    total_simulations = Column(Integer, nullable=False)
    completed_simulations = Column(Integer, default=0)
    failed_simulations = Column(Integer, default=0)

    status = Column(String(20), default="queued")

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    started_at = Column(DateTime(timezone=True))
    completed_at = Column(DateTime(timezone=True))

    user_id = Column(String(100))
    config = Column(_JSON_TYPE)
    results_summary = Column(_JSON_TYPE)
    error_message = Column(Text)

    def __repr__(self):
        return f"<BatchJob(id={self.job_id}, status={self.status}, progress={self.completed_simulations}/{self.total_simulations})>"


class KPIMeasurement(Base):
    """KPI measurements from simulations"""

    __tablename__ = "kpi_measurements"

    id = Column(Integer, primary_key=True)
    organization_id = Column(UUIDCompat(), nullable=True, index=True)
    measurement_id = Column(UUIDCompat(), unique=True, default=uuid.uuid4)
    simulation_id = Column(UUIDCompat())

    measured_at = Column(DateTime(timezone=True), server_default=func.now())

    kpi_name = Column(String(100), nullable=False)
    kpi_value = Column(Float, nullable=False)
    kpi_unit = Column(String(50))

    target_value = Column(Float)
    ucl = Column(Float)
    lcl = Column(Float)
    usl = Column(Float)
    lsl = Column(Float)

    within_control = Column(Boolean)
    within_spec = Column(Boolean)

    tool_id = Column(String(100))
    recipe_id = Column(String(100))
    wafer_id = Column(String(100))
    lot_id = Column(String(100))
    custom_metadata = Column(_JSON_TYPE)

    def __repr__(self):
        return f"<KPIMeasurement(kpi={self.kpi_name}, value={self.kpi_value}, within_control={self.within_control})>"


class SPCViolation(Base):
    """SPC rule violations detected"""

    __tablename__ = "spc_violations"

    id = Column(Integer, primary_key=True)
    organization_id = Column(UUIDCompat(), nullable=True, index=True)
    violation_id = Column(UUIDCompat(), unique=True, default=uuid.uuid4)

    detected_at = Column(DateTime(timezone=True), server_default=func.now())

    rule_id = Column(String(50), nullable=False)
    rule_name = Column(String(255), nullable=False)
    severity = Column(String(20))

    z_score = Column(Float)
    window_indices = Column(_JSON_TYPE)

    kpi_name = Column(String(100))
    tool_id = Column(String(100))
    recipe_id = Column(String(100))

    suggested_causes = Column(_JSON_TYPE)
    recommended_actions = Column(_JSON_TYPE)

    acknowledged = Column(Boolean, default=False)
    acknowledged_by = Column(String(100))
    acknowledged_at = Column(DateTime(timezone=True))

    resolved = Column(Boolean, default=False)
    resolved_by = Column(String(100))
    resolved_at = Column(DateTime(timezone=True))
    resolution_notes = Column(Text)

    def __repr__(self):
        return f"<SPCViolation(rule={self.rule_id}, severity={self.severity}, resolved={self.resolved})>"


class MaintenanceRecommendation(Base):
    """Predictive maintenance recommendations"""

    __tablename__ = "maintenance_recommendations"

    id = Column(Integer, primary_key=True)
    organization_id = Column(UUIDCompat(), nullable=True, index=True)
    recommendation_id = Column(UUIDCompat(), unique=True, default=uuid.uuid4)

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    tool_id = Column(String(100), nullable=False)
    component = Column(String(255))

    action = Column(String(255), nullable=False)
    urgency = Column(String(20))

    confidence = Column(Float)
    estimated_downtime_hours = Column(Float)

    tool_health_score = Column(Float)
    failure_probability = Column(Float)

    supporting_data = Column(_JSON_TYPE)

    status = Column(String(20), default="open")
    scheduled_date = Column(DateTime(timezone=True))
    completed_date = Column(DateTime(timezone=True))

    assigned_to = Column(String(100))
    notes = Column(Text)

    def __repr__(self):
        return f"<MaintenanceRecommendation(tool={self.tool_id}, urgency={self.urgency}, status={self.status})>"


class CalibrationResult(Base):
    """Model calibration results"""

    __tablename__ = "calibration_results"

    id = Column(Integer, primary_key=True)
    organization_id = Column(UUIDCompat(), nullable=True, index=True)
    calibration_id = Column(UUIDCompat(), unique=True, default=uuid.uuid4)

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    method = Column(String(50), nullable=False)
    dopant = Column(String(50), nullable=False)

    optimized_params = Column(_JSON_TYPE, nullable=False)
    parameter_uncertainties = Column(_JSON_TYPE)

    initial_error = Column(Float)
    final_error = Column(Float)

    iterations = Column(Integer)
    convergence_status = Column(String(50))

    experimental_data = Column(_JSON_TYPE)
    fitted_data = Column(_JSON_TYPE)

    residuals = Column(_JSON_TYPE)
    r_squared = Column(Float)

    user_id = Column(String(100))
    notes = Column(Text)

    def __repr__(self):
        return f"<CalibrationResult(method={self.method}, dopant={self.dopant}, error={self.final_error})>"

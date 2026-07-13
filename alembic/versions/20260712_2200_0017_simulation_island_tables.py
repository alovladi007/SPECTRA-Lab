"""0017_simulation_island_tables

Phase 2.1: the six simulation-persistence tables (audit trail, batch jobs,
KPI measurements, SPC violations, maintenance recommendations, calibration
results). Their models previously lived on a private declarative_base() that
was UNIMPORTABLE (reserved `metadata` attribute) and pointed at a nonexistent
database — no migration ever created them, and every write silently failed.

organization_id is nullable (writers thread it from the authenticated user;
module-level helpers run admin-tenancy) with the standard tenant_isolation
RLS policy applied for direct-connection defense.

Revision ID: 20260712_2200_0017
Revises: 20260712_0900_0016
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20260712_2200_0017"
down_revision: Union[str, Sequence[str], None] = "20260712_0900_0016"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

GUC_NAME = "spectra.current_org_id"
ADMIN_VALUE = "admin"
POLICY_NAME = "tenant_isolation"
TABLES = [
    "simulation_audit",
    "batch_jobs",
    "kpi_measurements",
    "spc_violations",
    "maintenance_recommendations",
    "calibration_results",
]


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def _uuid_col():
    return sa.dialects.postgresql.UUID(as_uuid=True) if _is_postgres() else sa.String(36)


def _enable_rls(table: str) -> None:
    if not _is_postgres():
        return
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    predicate = (
        f"current_setting('{GUC_NAME}', true) = '{ADMIN_VALUE}'"
        f" OR organization_id::text = current_setting('{GUC_NAME}', true)"
    )
    op.execute(
        f"CREATE POLICY {POLICY_NAME} ON {table} "
        f"  USING ({predicate}) "
        f"  WITH CHECK ({predicate})"
    )


def upgrade() -> None:
    op.create_table(
        "batch_jobs",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("organization_id", _uuid_col(), nullable=True),
        sa.Column("job_id", _uuid_col(), nullable=True),
        sa.Column("job_name", sa.String(length=255), nullable=True),
        sa.Column("simulation_type", sa.String(length=50), nullable=False),
        sa.Column("total_simulations", sa.Integer(), nullable=False),
        sa.Column("completed_simulations", sa.Integer(), nullable=True),
        sa.Column("failed_simulations", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("user_id", sa.String(length=100), nullable=True),
        sa.Column(
            "config",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "results_summary",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("job_id"),
    )

    op.create_table(
        "calibration_results",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("organization_id", _uuid_col(), nullable=True),
        sa.Column("calibration_id", _uuid_col(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.Column("method", sa.String(length=50), nullable=False),
        sa.Column("dopant", sa.String(length=50), nullable=False),
        sa.Column(
            "optimized_params",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "parameter_uncertainties",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("initial_error", sa.Float(), nullable=True),
        sa.Column("final_error", sa.Float(), nullable=True),
        sa.Column("iterations", sa.Integer(), nullable=True),
        sa.Column("convergence_status", sa.String(length=50), nullable=True),
        sa.Column(
            "experimental_data",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "fitted_data",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "residuals",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("r_squared", sa.Float(), nullable=True),
        sa.Column("user_id", sa.String(length=100), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("calibration_id"),
    )

    op.create_table(
        "kpi_measurements",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("organization_id", _uuid_col(), nullable=True),
        sa.Column("measurement_id", _uuid_col(), nullable=True),
        sa.Column("simulation_id", _uuid_col(), nullable=True),
        sa.Column(
            "measured_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=True,
        ),
        sa.Column("kpi_name", sa.String(length=100), nullable=False),
        sa.Column("kpi_value", sa.Float(), nullable=False),
        sa.Column("kpi_unit", sa.String(length=50), nullable=True),
        sa.Column("target_value", sa.Float(), nullable=True),
        sa.Column("ucl", sa.Float(), nullable=True),
        sa.Column("lcl", sa.Float(), nullable=True),
        sa.Column("usl", sa.Float(), nullable=True),
        sa.Column("lsl", sa.Float(), nullable=True),
        sa.Column("within_control", sa.Boolean(), nullable=True),
        sa.Column("within_spec", sa.Boolean(), nullable=True),
        sa.Column("tool_id", sa.String(length=100), nullable=True),
        sa.Column("recipe_id", sa.String(length=100), nullable=True),
        sa.Column("wafer_id", sa.String(length=100), nullable=True),
        sa.Column("lot_id", sa.String(length=100), nullable=True),
        sa.Column(
            "custom_metadata",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("measurement_id"),
    )

    op.create_table(
        "maintenance_recommendations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("organization_id", _uuid_col(), nullable=True),
        sa.Column("recommendation_id", _uuid_col(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.Column("tool_id", sa.String(length=100), nullable=False),
        sa.Column("component", sa.String(length=255), nullable=True),
        sa.Column("action", sa.String(length=255), nullable=False),
        sa.Column("urgency", sa.String(length=20), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("estimated_downtime_hours", sa.Float(), nullable=True),
        sa.Column("tool_health_score", sa.Float(), nullable=True),
        sa.Column("failure_probability", sa.Float(), nullable=True),
        sa.Column(
            "supporting_data",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("status", sa.String(length=20), nullable=True),
        sa.Column("scheduled_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("assigned_to", sa.String(length=100), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("recommendation_id"),
    )

    op.create_table(
        "simulation_audit",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("organization_id", _uuid_col(), nullable=True),
        sa.Column("simulation_id", _uuid_col(), nullable=True),
        sa.Column("run_id", sa.String(length=100), nullable=True),
        sa.Column("recipe_id", sa.String(length=100), nullable=True),
        sa.Column("simulation_type", sa.String(length=50), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("user_id", sa.String(length=100), nullable=True),
        sa.Column("user_email", sa.String(length=255), nullable=True),
        sa.Column(
            "parameters",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "results",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("status", sa.String(length=20), nullable=True),
        sa.Column("execution_time_ms", sa.Integer(), nullable=True),
        sa.Column("memory_mb", sa.Float(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("error_traceback", sa.Text(), nullable=True),
        sa.Column(
            "custom_metadata",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "tags",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("git_commit", sa.String(length=40), nullable=True),
        sa.Column("module_version", sa.String(length=20), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("simulation_id"),
    )

    op.create_table(
        "spc_violations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("organization_id", _uuid_col(), nullable=True),
        sa.Column("violation_id", _uuid_col(), nullable=True),
        sa.Column(
            "detected_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=True,
        ),
        sa.Column("rule_id", sa.String(length=50), nullable=False),
        sa.Column("rule_name", sa.String(length=255), nullable=False),
        sa.Column("severity", sa.String(length=20), nullable=True),
        sa.Column("z_score", sa.Float(), nullable=True),
        sa.Column(
            "window_indices",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("kpi_name", sa.String(length=100), nullable=True),
        sa.Column("tool_id", sa.String(length=100), nullable=True),
        sa.Column("recipe_id", sa.String(length=100), nullable=True),
        sa.Column(
            "suggested_causes",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "recommended_actions",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("acknowledged", sa.Boolean(), nullable=True),
        sa.Column("acknowledged_by", sa.String(length=100), nullable=True),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolved", sa.Boolean(), nullable=True),
        sa.Column("resolved_by", sa.String(length=100), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolution_notes", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("violation_id"),
    )

    op.create_index(
        op.f("ix_batch_jobs_organization_id"), "batch_jobs", ["organization_id"], unique=False
    )
    op.create_index(
        op.f("ix_calibration_results_organization_id"),
        "calibration_results",
        ["organization_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_kpi_measurements_organization_id"),
        "kpi_measurements",
        ["organization_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_maintenance_recommendations_organization_id"),
        "maintenance_recommendations",
        ["organization_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_simulation_audit_organization_id"),
        "simulation_audit",
        ["organization_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_spc_violations_organization_id"),
        "spc_violations",
        ["organization_id"],
        unique=False,
    )

    for _t in TABLES:
        _enable_rls(_t)


def downgrade() -> None:
    for _t in TABLES:
        if _is_postgres():
            op.execute(f"DROP POLICY IF EXISTS {POLICY_NAME} ON {_t}")
        op.drop_table(_t)

"""PdM orphan tables to alembic — Phase A2 (reliability-team focus)

Revision ID: 20260511_1600_0008
Revises: 20260510_1400_0007
Create Date: 2026-05-11 16:00:00.000000

Brings three predictive-maintenance / equipment-lifecycle tables under
alembic. Before this migration, the three tables existed at runtime
*only* because `services/analysis/app/main.py:88` calls
`Base.metadata.create_all()` on boot — i.e. they were silently created
outside the migration system, which is the dual-source-of-truth anti-
pattern the project flagged as gap #4 in BUILD_PLAN.md.

Tables introduced
-----------------
- equipment_calibrations  (services/analysis/app/models/calibration.py)
- equipment_health        (services/analysis/app/models/predictive_maintenance.py)
- maintenance_events      (services/analysis/app/models/predictive_maintenance.py)

Plus the three Postgres ENUM types that back the `status` / `event_type`
columns (`calibrationstatus`, `equipmentstatus`, `maintenanceeventtype`).
ENUM types are declared first so the column DDL can reference them.

Why these three, not all 77 orphan tables
-----------------------------------------
A wider audit (see roadmap A2 ticket) identified ~77 SQLAlchemy models
that lack `op.create_table` in any migration. Migrating all 77 in a
single PR is high-risk and unreviewable. The three tables in this
migration are the highest-priority subset because they are the
reliability-team-focused schema — calibration tracking, equipment
health scores / failure prediction, and maintenance event audit. Those
features are exactly what the platform's target buyer (fab reliability
teams) cares about. The remaining ~74 orphan tables will be brought in
by domain in follow-up migrations:
    0009: oxidation / diffusion run/recipe/result tables
    0010: CVD run/recipe/result/telemetry tables
    0011: CMP/PVD domain tables
    0012: process_control telemetry + RTP/implant tables
    0013: ML/AutoML/feature store tables
    0014: LIMS additional tables (lots, notebook_entries, etc.)
Once those land, `services/analysis/app/main.py:88`'s call to
`Base.metadata.create_all()` can be removed — that is the final step
of BUILD_PLAN gap #4.

Re-introducing the CHECK constraints PR #1 deferred
---------------------------------------------------
PR #1 (`fix(db): unblock alembic 0006`) deferred three CHECK constraints
on `equipment_calibrations.status`, `equipment_health.status`, and
`maintenance_events.event_type`. They're NOT re-introduced here, on
purpose: SQLAlchemy's `SQLEnum(EnumClass)` already creates a Postgres
ENUM type that constrains the column to exactly the enum's value set.
A separate CHECK constraint with a hand-coded value list is redundant
at best, and at worst drifts from the enum (which is what bit 0006 in
the first place — its CHECK list used uppercase `VALID/DUE_SOON/...`
while the enum values are lowercase `valid/due_soon/...`).
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20260511_1600_0008"
down_revision = "20260510_1400_0007"
branch_labels = None
depends_on = None


# ENUM type names. Postgres-generated names follow `<enumclassname>`
# (lowercased) by default in SQLAlchemy. Kept as module-level constants
# so upgrade and downgrade reference the same string.
ENUM_CALIBRATION_STATUS = "calibrationstatus"
ENUM_EQUIPMENT_STATUS = "equipmentstatus"
ENUM_MAINTENANCE_EVENT_TYPE = "maintenanceeventtype"


def upgrade():
    """Create the three PdM tables and their backing ENUM types."""

    # ------------------------------------------------------------------
    # ENUM types — must be declared before any column references them.
    # `create_type=False` on the column-side sa.Enum prevents alembic
    # from trying to re-create the type a second time.
    # ------------------------------------------------------------------
    calibration_status_enum = postgresql.ENUM(
        "valid",
        "due_soon",
        "expired",
        name=ENUM_CALIBRATION_STATUS,
        create_type=False,
    )
    equipment_status_enum = postgresql.ENUM(
        "healthy",
        "warning",
        "critical",
        name=ENUM_EQUIPMENT_STATUS,
        create_type=False,
    )
    maintenance_event_type_enum = postgresql.ENUM(
        "preventive",
        "corrective",
        "predictive",
        "inspection",
        name=ENUM_MAINTENANCE_EVENT_TYPE,
        create_type=False,
    )

    calibration_status_enum.create(op.get_bind(), checkfirst=True)
    equipment_status_enum.create(op.get_bind(), checkfirst=True)
    maintenance_event_type_enum.create(op.get_bind(), checkfirst=True)

    # ------------------------------------------------------------------
    # equipment_calibrations — calibration record + compliance status.
    # Mirrors services/analysis/app/models/calibration.py.
    # ------------------------------------------------------------------
    op.create_table(
        "equipment_calibrations",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
        ),
        sa.Column("org_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("equipment_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("equipment_name", sa.String(length=255), nullable=False),
        sa.Column("equipment_type", sa.String(length=100), nullable=True),
        sa.Column("calibration_date", sa.DateTime(timezone=True), nullable=False),
        sa.Column("next_calibration_date", sa.DateTime(timezone=True), nullable=False),
        sa.Column("interval_days", sa.Integer(), nullable=False),
        sa.Column("calibration_standard", sa.String(length=255), nullable=True),
        sa.Column("performed_by", sa.String(length=255), nullable=False),
        sa.Column("certificate_number", sa.String(length=100), nullable=True, unique=True),
        sa.Column("status", calibration_status_enum, nullable=False, server_default="valid"),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("metadata_json", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_equipment_calibrations_org_id",
        "equipment_calibrations",
        ["org_id"],
    )
    op.create_index(
        "ix_equipment_calibrations_equipment_id",
        "equipment_calibrations",
        ["equipment_id"],
    )
    op.create_index(
        "ix_equipment_calibrations_next_date",
        "equipment_calibrations",
        ["next_calibration_date"],
    )
    op.create_index(
        "ix_equipment_calibrations_status",
        "equipment_calibrations",
        ["status"],
    )
    op.create_index(
        "ix_equipment_calibrations_org_equipment",
        "equipment_calibrations",
        ["org_id", "equipment_id"],
    )
    op.create_index(
        "ix_equipment_calibrations_org_status",
        "equipment_calibrations",
        ["org_id", "status"],
    )

    # ------------------------------------------------------------------
    # equipment_health — current health score + failure prediction.
    # Mirrors services/analysis/app/models/predictive_maintenance.py.
    # ------------------------------------------------------------------
    op.create_table(
        "equipment_health",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("org_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("equipment_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("equipment_name", sa.String(length=255), nullable=False),
        sa.Column("equipment_type", sa.String(length=100), nullable=True),
        sa.Column("health_score", sa.Float(), nullable=False),
        sa.Column("predicted_failure_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("failure_probability", sa.Float(), nullable=False),
        sa.Column("mtbf_hours", sa.Float(), nullable=True),
        sa.Column("mttr_hours", sa.Float(), nullable=True),
        sa.Column("last_maintenance_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_maintenance_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("sensor_data", postgresql.JSONB(), nullable=True),
        sa.Column("anomalies", postgresql.JSONB(), nullable=True),
        sa.Column("recommendations", postgresql.JSONB(), nullable=True),
        sa.Column("status", equipment_status_enum, nullable=False, server_default="healthy"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_equipment_health_org_id", "equipment_health", ["org_id"])
    op.create_index("ix_equipment_health_equipment_id", "equipment_health", ["equipment_id"])
    op.create_index(
        "ix_equipment_health_predicted_failure",
        "equipment_health",
        ["predicted_failure_date"],
    )
    op.create_index(
        "ix_equipment_health_next_maintenance",
        "equipment_health",
        ["next_maintenance_date"],
    )
    op.create_index("ix_equipment_health_status", "equipment_health", ["status"])
    op.create_index(
        "ix_equipment_health_org_equipment",
        "equipment_health",
        ["org_id", "equipment_id"],
    )
    op.create_index(
        "ix_equipment_health_org_status",
        "equipment_health",
        ["org_id", "status"],
    )

    # ------------------------------------------------------------------
    # maintenance_events — audit log of maintenance activities.
    # Mirrors services/analysis/app/models/predictive_maintenance.py.
    # ------------------------------------------------------------------
    op.create_table(
        "maintenance_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("org_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("equipment_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "event_type",
            maintenance_event_type_enum,
            nullable=False,
            server_default="preventive",
        ),
        sa.Column("performed_date", sa.DateTime(timezone=True), nullable=False),
        sa.Column("downtime_hours", sa.Float(), nullable=False, server_default="0"),
        sa.Column("cost", sa.Float(), nullable=False, server_default="0"),
        sa.Column("technician", sa.String(length=255), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("parts_replaced", postgresql.JSONB(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_maintenance_events_org_id", "maintenance_events", ["org_id"])
    op.create_index("ix_maintenance_events_equipment_id", "maintenance_events", ["equipment_id"])
    op.create_index("ix_maintenance_events_event_type", "maintenance_events", ["event_type"])
    op.create_index(
        "ix_maintenance_events_performed_date",
        "maintenance_events",
        ["performed_date"],
    )
    op.create_index(
        "ix_maintenance_events_org_equipment",
        "maintenance_events",
        ["org_id", "equipment_id"],
    )
    op.create_index(
        "ix_maintenance_events_org_type",
        "maintenance_events",
        ["org_id", "event_type"],
    )


def downgrade():
    """Drop the three tables and their backing ENUM types in reverse order."""

    op.drop_index("ix_maintenance_events_org_type", table_name="maintenance_events")
    op.drop_index("ix_maintenance_events_org_equipment", table_name="maintenance_events")
    op.drop_index("ix_maintenance_events_performed_date", table_name="maintenance_events")
    op.drop_index("ix_maintenance_events_event_type", table_name="maintenance_events")
    op.drop_index("ix_maintenance_events_equipment_id", table_name="maintenance_events")
    op.drop_index("ix_maintenance_events_org_id", table_name="maintenance_events")
    op.drop_table("maintenance_events")

    op.drop_index("ix_equipment_health_org_status", table_name="equipment_health")
    op.drop_index("ix_equipment_health_org_equipment", table_name="equipment_health")
    op.drop_index("ix_equipment_health_status", table_name="equipment_health")
    op.drop_index("ix_equipment_health_next_maintenance", table_name="equipment_health")
    op.drop_index("ix_equipment_health_predicted_failure", table_name="equipment_health")
    op.drop_index("ix_equipment_health_equipment_id", table_name="equipment_health")
    op.drop_index("ix_equipment_health_org_id", table_name="equipment_health")
    op.drop_table("equipment_health")

    op.drop_index("ix_equipment_calibrations_org_status", table_name="equipment_calibrations")
    op.drop_index("ix_equipment_calibrations_org_equipment", table_name="equipment_calibrations")
    op.drop_index("ix_equipment_calibrations_status", table_name="equipment_calibrations")
    op.drop_index("ix_equipment_calibrations_next_date", table_name="equipment_calibrations")
    op.drop_index("ix_equipment_calibrations_equipment_id", table_name="equipment_calibrations")
    op.drop_index("ix_equipment_calibrations_org_id", table_name="equipment_calibrations")
    op.drop_table("equipment_calibrations")

    # Drop ENUM types last — Postgres prevents dropping a type that's
    # still referenced by any column.
    op.execute(f"DROP TYPE IF EXISTS {ENUM_MAINTENANCE_EVENT_TYPE}")
    op.execute(f"DROP TYPE IF EXISTS {ENUM_EQUIPMENT_STATUS}")
    op.execute(f"DROP TYPE IF EXISTS {ENUM_CALIBRATION_STATUS}")

"""0016_pc_jobs_table

Persistent storage for process_control background jobs (Phase 1.2).

The pc API and its Celery worker are separate processes; the previous
in-memory JobStore meant the API never saw a worker's progress updates and
every job vanished on restart. This table is the shared source of truth.

Tenant-scoped under the same `tenant_isolation` RLS policy as migrations
0009-0015 (organization_id + the spectra.current_org_id GUC).

Revision ID: 20260712_0900_0016
Revises: 20260604_1800_0015
Create Date: 2026-07-12
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20260712_0900_0016"
down_revision: Union[str, Sequence[str], None] = "20260604_1800_0015"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

GUC_NAME = "spectra.current_org_id"
ADMIN_VALUE = "admin"
POLICY_NAME = "tenant_isolation"
TABLE = "pc_jobs"


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def _uuid_col():
    return sa.dialects.postgresql.UUID(as_uuid=True) if _is_postgres() else sa.String(36)


def _jsonb_col():
    return sa.dialects.postgresql.JSONB if _is_postgres() else sa.JSON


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


def _disable_rls(table: str) -> None:
    if not _is_postgres():
        return
    op.execute(f"DROP POLICY IF EXISTS {POLICY_NAME} ON {table}")
    op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")


def upgrade() -> None:
    op.create_table(
        TABLE,
        # Celery task ids double as job ids -> string PK, not UUID.
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("organization_id", _uuid_col(), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("job_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("progress", sa.Float, nullable=False, server_default="0"),
        sa.Column(
            "current_step",
            sa.String(length=256),
            nullable=False,
            server_default="Initializing",
        ),
        sa.Column("recipe_data", _jsonb_col(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("retry_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("logs_uri", sa.String(length=512), nullable=True),
        sa.Column("artifacts", _jsonb_col(), nullable=False),
        sa.Column("job_metadata", _jsonb_col(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_pc_jobs_run_id", TABLE, ["run_id"])
    op.create_index("ix_pc_jobs_organization_id", TABLE, ["organization_id"])
    op.create_index("ix_pc_jobs_status", TABLE, ["status"])
    # The jobs list is always newest-first within an org.
    op.create_index("ix_pc_jobs_org_created", TABLE, ["organization_id", "created_at"])
    _enable_rls(TABLE)


def downgrade() -> None:
    _disable_rls(TABLE)
    op.drop_index("ix_pc_jobs_org_created", table_name=TABLE)
    op.drop_index("ix_pc_jobs_status", table_name=TABLE)
    op.drop_index("ix_pc_jobs_organization_id", table_name=TABLE)
    op.drop_index("ix_pc_jobs_run_id", table_name=TABLE)
    op.drop_table(TABLE)

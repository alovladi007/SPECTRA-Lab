"""notifications table + RLS (Phase 6.2)

The header dropdown was an honest empty shell ("No notifications") because
nothing persisted events. This adds the notifications table fed by the
run-completion paths, SPC violation summaries, and the calibration-due
sweep, with the same tenant_isolation RLS the rest of the platform uses.

Revision ID: 20260716_1200_0021
Revises: 20260715_1800_0020
Create Date: 2026-07-16
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID  # noqa: F401 (dialect import parity)

revision: str = "20260716_1200_0021"
down_revision: Union[str, Sequence[str], None] = "20260715_1800_0020"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

GUC = "spectra.current_org_id"
ADMIN = "admin"
TABLE = "notifications"


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    op.create_table(
        TABLE,
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column(
            "organization_id",
            UUID(as_uuid=True),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("type", sa.String(50), nullable=False),
        sa.Column("severity", sa.String(20), nullable=False, server_default="info"),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("message", sa.Text(), nullable=True),
        sa.Column("entity_type", sa.String(50), nullable=True),
        sa.Column("entity_id", sa.String(64), nullable=True),
        sa.Column("read_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.TIMESTAMP(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_notifications_organization_id", TABLE, ["organization_id"])
    op.create_index("ix_notifications_user_id", TABLE, ["user_id"])
    op.create_index("ix_notifications_org_created", TABLE, ["organization_id", "created_at"])

    if not _is_postgres():
        return

    # Partial index backing the dropdown's unread-count query.
    op.execute(
        f"CREATE INDEX ix_notifications_org_unread ON {TABLE} "
        f"(organization_id) WHERE read_at IS NULL"
    )

    # Same tenant_isolation shape as every other org-scoped table: the
    # admin GUC (workers/seeds) sees everything, a request session sees
    # only its org, and WITH CHECK stops cross-org writes.
    predicate = (
        f"current_setting('{GUC}', true) = '{ADMIN}'"
        f" OR organization_id::text = current_setting('{GUC}', true)"
    )
    op.execute(
        f"ALTER TABLE {TABLE} ALTER COLUMN organization_id SET DEFAULT "
        f"NULLIF(current_setting('{GUC}', true), '{ADMIN}')::uuid"
    )
    op.execute(f"ALTER TABLE {TABLE} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {TABLE} FORCE ROW LEVEL SECURITY")
    op.execute(
        f"CREATE POLICY tenant_isolation ON {TABLE} "
        f"USING ({predicate}) WITH CHECK ({predicate})"
    )


def downgrade() -> None:
    if _is_postgres():
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {TABLE}")
    op.drop_table(TABLE)

"""user_sessions table + RLS (Phase 7c — session management)

Sessions were only visible as opaque JWTs: revocation worked (jti
blacklist) but nothing could LIST a user's live sessions. This table is
the human-facing ledger — written at login, rotated at refresh, removed
at logout/revoke. The jti blacklist stays authoritative for validity.

Revision ID: 20260804_1200_0025
Revises: 20260803_1000_0024
Create Date: 2026-08-04
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision: str = "20260804_1200_0025"
down_revision: Union[str, Sequence[str], None] = "20260803_1000_0024"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

GUC = "spectra.current_org_id"
ADMIN = "admin"
TABLE = "user_sessions"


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
            nullable=False,
        ),
        sa.Column("refresh_jti", sa.String(64), nullable=False),
        sa.Column("user_agent", sa.String(400), nullable=True),
        sa.Column("ip_address", sa.String(64), nullable=True),
        sa.Column("last_seen_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("expires_at", sa.TIMESTAMP(timezone=True), nullable=False),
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
    op.create_index("ix_user_sessions_organization_id", TABLE, ["organization_id"])
    op.create_index("ix_user_sessions_user_id", TABLE, ["user_id"])
    op.create_index("ix_user_sessions_jti", TABLE, ["refresh_jti"], unique=True)

    if not _is_postgres():
        return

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

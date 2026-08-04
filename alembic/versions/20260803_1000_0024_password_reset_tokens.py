"""password_reset_tokens table + RLS (Phase 7 — account lifecycle)

Before this, the platform had no self-service password recovery and no way
to invite a user with a set-your-own-password link: password_hash could
only be set by seed scripts or bootstrap_admin. This table backs both
flows: forgot-password (purpose='reset', 30 min) and admin invites
(purpose='invite', 7 days). Only the SHA-256 of the token is stored.

Revision ID: 20260803_1000_0024
Revises: 20260717_0900_0023
Create Date: 2026-08-03
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision: str = "20260803_1000_0024"
down_revision: Union[str, Sequence[str], None] = "20260717_0900_0023"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

GUC = "spectra.current_org_id"
ADMIN = "admin"
TABLE = "password_reset_tokens"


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
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("purpose", sa.String(20), nullable=False, server_default="reset"),
        sa.Column("expires_at", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("used_at", sa.TIMESTAMP(timezone=True), nullable=True),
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
    op.create_index("ix_password_reset_tokens_organization_id", TABLE, ["organization_id"])
    op.create_index("ix_password_reset_tokens_user_id", TABLE, ["user_id"])
    op.create_index("ix_password_reset_tokens_hash", TABLE, ["token_hash"], unique=True)

    if not _is_postgres():
        return

    # Same tenant_isolation shape as every other org-scoped table.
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

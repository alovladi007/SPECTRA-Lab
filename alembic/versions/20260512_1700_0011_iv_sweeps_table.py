"""iv_sweeps table — persisted record of every SCPI I-V sweep

Revision ID: 20260512_1700_0011
Revises: 20260512_1400_0010
Create Date: 2026-05-12 17:00:00.000000

Backs the POST /api/v1/instruments/{id}/iv-sweep endpoint with
durable storage. Every successful (or failed) sweep produces one
row in `iv_sweeps`, scoped to the user's organization and protected
by the same `tenant_isolation` RLS policy as every other tenant-
scoped table.

Why a dedicated table (vs. fitting into the existing `runs` table)
------------------------------------------------------------------
`runs` is process-execution scoped — CVD/diffusion/oxidation/etc.
runs that represent a chamber doing a thing for minutes-to-hours.
An I-V sweep is short (seconds) and is a *measurement*, not a run.
Conceptually the right relationship is `sweep -> belongs_to_run`
later, when sweeps happen mid-process. For now a sweep is its own
top-level entity owned by an instrument + user.

Columns
-------
id              UUID PK
organization_id UUID FK organizations, NOT NULL — RLS-scoped
user_id         UUID FK users — who triggered the sweep
instrument_id   VARCHAR — instrument slug from the registry
                (e.g., "bench-a"); not a FK because the registry
                today is config-driven, not DB-driven. When the
                LIMS `instruments` UI lands, this can be FK'd.
status          VARCHAR — "completed" | "failed"
start_v         FLOAT — first voltage in sweep
stop_v          FLOAT — last voltage in sweep
steps           INTEGER — number of points requested
settle_delay_s  FLOAT — per-step settle delay
readings        JSONB — list of {voltage, current, resistance?, power}
                — same shape the HTTP response returns. Stored as JSONB
                so the DB can index/filter/aggregate over individual
                readings later (e.g., "find sweeps that hit compliance
                limit"); flat dump that the API can return verbatim.
error_message   TEXT, nullable — populated when status="failed"
duration_ms     FLOAT — wall-clock duration
started_at      TIMESTAMPTZ NOT NULL — set at row creation
completed_at    TIMESTAMPTZ — set when the sweep finishes (success or fail)

Indexes
-------
- (organization_id) — for RLS filter performance.
- (instrument_id, started_at DESC) — "list recent sweeps for instrument X".
- (organization_id, user_id, started_at DESC) — "my org's recent sweeps".

RLS
---
Same `tenant_isolation` policy as the other 27 tenant-scoped tables
(installed by migrations 0009 + 0010). USING + WITH CHECK both gate
on `current_setting('spectra.current_org_id', true)` matching
`organization_id::text` (or the literal 'admin' for the admin-mode
bypass used by login / cross-org reporting).
"""

from alembic import op
import sqlalchemy as sa

revision = "20260512_1700_0011"
down_revision = "20260512_1400_0010"
branch_labels = None
depends_on = None


GUC_NAME = "spectra.current_org_id"
ADMIN_VALUE = "admin"
POLICY_NAME = "tenant_isolation"


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade():
    op.create_table(
        "iv_sweeps",
        sa.Column(
            "id",
            sa.dialects.postgresql.UUID(as_uuid=True) if _is_postgres() else sa.String(36),
            primary_key=True,
        ),
        sa.Column(
            "organization_id",
            sa.dialects.postgresql.UUID(as_uuid=True) if _is_postgres() else sa.String(36),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            sa.dialects.postgresql.UUID(as_uuid=True) if _is_postgres() else sa.String(36),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("instrument_id", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("start_v", sa.Float, nullable=False),
        sa.Column("stop_v", sa.Float, nullable=False),
        sa.Column("steps", sa.Integer, nullable=False),
        sa.Column("settle_delay_s", sa.Float, nullable=False, server_default="0"),
        sa.Column(
            "readings",
            sa.dialects.postgresql.JSONB if _is_postgres() else sa.JSON,
            nullable=False,
            server_default="[]" if _is_postgres() else None,
        ),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("duration_ms", sa.Float, nullable=True),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_index("ix_iv_sweeps_organization_id", "iv_sweeps", ["organization_id"])
    op.create_index(
        "ix_iv_sweeps_instrument_started",
        "iv_sweeps",
        ["instrument_id", sa.text("started_at DESC")],
    )
    op.create_index(
        "ix_iv_sweeps_org_user_started",
        "iv_sweeps",
        ["organization_id", "user_id", sa.text("started_at DESC")],
    )

    # Tenant-isolation RLS — same policy shape as migrations 0009/0010.
    # SQLite (tests) short-circuits: no GUCs, no RLS.
    if not _is_postgres():
        return

    op.execute("ALTER TABLE iv_sweeps ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE iv_sweeps FORCE ROW LEVEL SECURITY")
    predicate = (
        f"current_setting('{GUC_NAME}', true) = '{ADMIN_VALUE}'"
        f" OR organization_id::text = current_setting('{GUC_NAME}', true)"
    )
    op.execute(
        f"CREATE POLICY {POLICY_NAME} ON iv_sweeps "
        f"  USING ({predicate}) "
        f"  WITH CHECK ({predicate})"
    )


def downgrade():
    if _is_postgres():
        op.execute(f"DROP POLICY IF EXISTS {POLICY_NAME} ON iv_sweeps")
        op.execute("ALTER TABLE iv_sweeps NO FORCE ROW LEVEL SECURITY")
        op.execute("ALTER TABLE iv_sweeps DISABLE ROW LEVEL SECURITY")
    op.drop_index("ix_iv_sweeps_org_user_started", table_name="iv_sweeps")
    op.drop_index("ix_iv_sweeps_instrument_started", table_name="iv_sweeps")
    op.drop_index("ix_iv_sweeps_organization_id", table_name="iv_sweeps")
    op.drop_table("iv_sweeps")

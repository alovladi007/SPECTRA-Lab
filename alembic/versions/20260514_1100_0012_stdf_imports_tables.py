"""stdf_imports + stdf_parametric_summaries tables

Revision ID: 20260514_1100_0012
Revises: 20260512_1700_0011
Create Date: 2026-05-14 11:00:00.000000

Backs the POST /api/v1/stdf/imports endpoint with durable storage.
Every successful upload produces one `stdf_imports` row plus N
`stdf_parametric_summaries` rows (one per unique test_num seen).
Both tables are tenant-scoped under the same `tenant_isolation`
RLS policy as the other 28 tenant-scoped tables — historical yield
trends and Cpk distributions become queryable per-org.

Why two tables, not one with a JSONB array of summaries?
--------------------------------------------------------
The parametric summary is the high-value query target — fab engineers
ask "show me Cpk trend over the last 30 lots for test_num 100." That
query against a JSONB array would need a CROSS JOIN LATERAL on every
import; against a normal table it's an indexed query. The trade-off:
N inserts per upload (typically 50-500 parametric tests per STDF file),
which is fine via bulk-insert.

Yield summary aggregates (total_dut / passed / failed / yield_pct /
bin_counts) live on the import row directly — they're scalar/JSONB
and don't need normalization. Same for the wafer map (JSONB blob on
the import row; one wafer's worth of dies is small JSON).

Tables
------

stdf_imports
  id              UUID PK
  organization_id UUID FK organizations, NOT NULL — RLS-scoped
  user_id         UUID FK users, NULLABLE on user deletion
  filename        VARCHAR — original upload filename
  size_bytes      BIGINT — raw STDF file size
  parse_duration_ms  FLOAT
  -- File provenance from MIR
  lot_id          VARCHAR(128), nullable, indexed
  part_typ        VARCHAR(128), nullable
  tstr_typ        VARCHAR(128), nullable
  -- Yield aggregates
  total_dut       INTEGER
  passed          INTEGER
  failed          INTEGER
  yield_pct       FLOAT
  bin_counts      JSONB — hard_bin → count histogram
  -- Wafer geometry
  x_min / x_max   INTEGER, nullable
  y_min / y_max   INTEGER, nullable
  wafer_map_json  JSONB, nullable — per-die [{x, y, hard_bin, passed, part_id}]
  -- Parser diagnostics
  unknown_record_count  INTEGER
  warnings        JSONB — list of warning strings
  created_at      TIMESTAMPTZ NOT NULL

stdf_parametric_summaries
  id              UUID PK
  organization_id UUID FK organizations, NOT NULL — RLS-scoped
                  (denormalized for RLS performance; matches import.org)
  stdf_import_id  UUID FK stdf_imports ON DELETE CASCADE, indexed
  test_num        INTEGER NOT NULL
  test_txt        VARCHAR(256)
  units           VARCHAR(32)
  count           INTEGER
  invalid         INTEGER
  mean / std / min / max / p1 / p50 / p99   FLOAT
  lo_limit        FLOAT, nullable
  hi_limit        FLOAT, nullable
  cpk             FLOAT, nullable — None when no limits or non-finite
  out_of_limits   INTEGER

Indexes
-------
- stdf_imports(organization_id) — RLS filter
- stdf_imports(organization_id, created_at DESC) — "my recent imports"
- stdf_imports(lot_id) — "all imports for lot X"
- stdf_parametric_summaries(stdf_import_id) — "summaries for this import"
- stdf_parametric_summaries(organization_id, test_num, mean) — Cpk drift queries
- stdf_parametric_summaries(organization_id) — RLS filter

RLS
---
Same `tenant_isolation` policy shape as migrations 0009-0011. USING +
WITH CHECK both gate on `current_setting('spectra.current_org_id',
true)` matching `organization_id::text` (or the literal 'admin' for
the admin-mode bypass).
"""

from alembic import op
import sqlalchemy as sa

revision = "20260514_1100_0012"
down_revision = "20260512_1700_0011"
branch_labels = None
depends_on = None


GUC_NAME = "spectra.current_org_id"
ADMIN_VALUE = "admin"
POLICY_NAME = "tenant_isolation"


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


def upgrade():
    # ----------------------------------------------------------------------
    # stdf_imports
    # ----------------------------------------------------------------------
    op.create_table(
        "stdf_imports",
        sa.Column("id", _uuid_col(), primary_key=True),
        sa.Column(
            "organization_id",
            _uuid_col(),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            _uuid_col(),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("filename", sa.String(length=512), nullable=False),
        sa.Column("size_bytes", sa.BigInteger, nullable=False),
        sa.Column("parse_duration_ms", sa.Float, nullable=False),
        # Provenance from MIR.
        sa.Column("lot_id", sa.String(length=128), nullable=True),
        sa.Column("part_typ", sa.String(length=128), nullable=True),
        sa.Column("tstr_typ", sa.String(length=128), nullable=True),
        # Yield aggregates.
        sa.Column("total_dut", sa.Integer, nullable=False, server_default="0"),
        sa.Column("passed", sa.Integer, nullable=False, server_default="0"),
        sa.Column("failed", sa.Integer, nullable=False, server_default="0"),
        sa.Column("yield_pct", sa.Float, nullable=False, server_default="0"),
        sa.Column(
            "bin_counts",
            _jsonb_col(),
            nullable=False,
            server_default="{}" if _is_postgres() else None,
        ),
        # Wafer geometry.
        sa.Column("x_min", sa.Integer, nullable=True),
        sa.Column("x_max", sa.Integer, nullable=True),
        sa.Column("y_min", sa.Integer, nullable=True),
        sa.Column("y_max", sa.Integer, nullable=True),
        sa.Column("wafer_map_json", _jsonb_col(), nullable=True),
        # Diagnostics.
        sa.Column("unknown_record_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column(
            "warnings",
            _jsonb_col(),
            nullable=False,
            server_default="[]" if _is_postgres() else None,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )

    op.create_index("ix_stdf_imports_organization_id", "stdf_imports", ["organization_id"])
    op.create_index(
        "ix_stdf_imports_org_created",
        "stdf_imports",
        ["organization_id", sa.text("created_at DESC")],
    )
    op.create_index("ix_stdf_imports_lot_id", "stdf_imports", ["lot_id"])

    _enable_rls("stdf_imports")

    # ----------------------------------------------------------------------
    # stdf_parametric_summaries
    # ----------------------------------------------------------------------
    op.create_table(
        "stdf_parametric_summaries",
        sa.Column("id", _uuid_col(), primary_key=True),
        sa.Column(
            "organization_id",
            _uuid_col(),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "stdf_import_id",
            _uuid_col(),
            sa.ForeignKey("stdf_imports.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("test_num", sa.Integer, nullable=False),
        sa.Column("test_txt", sa.String(length=256), nullable=False, server_default=""),
        sa.Column("units", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("invalid", sa.Integer, nullable=False, server_default="0"),
        sa.Column("mean", sa.Float, nullable=False, server_default="0"),
        sa.Column("std", sa.Float, nullable=False, server_default="0"),
        sa.Column("min", sa.Float, nullable=False, server_default="0"),
        sa.Column("max", sa.Float, nullable=False, server_default="0"),
        sa.Column("p1", sa.Float, nullable=False, server_default="0"),
        sa.Column("p50", sa.Float, nullable=False, server_default="0"),
        sa.Column("p99", sa.Float, nullable=False, server_default="0"),
        sa.Column("lo_limit", sa.Float, nullable=True),
        sa.Column("hi_limit", sa.Float, nullable=True),
        sa.Column("cpk", sa.Float, nullable=True),
        sa.Column("out_of_limits", sa.Integer, nullable=False, server_default="0"),
    )

    op.create_index(
        "ix_stdf_psum_import_id",
        "stdf_parametric_summaries",
        ["stdf_import_id"],
    )
    op.create_index(
        "ix_stdf_psum_organization_id",
        "stdf_parametric_summaries",
        ["organization_id"],
    )
    op.create_index(
        "ix_stdf_psum_org_test_mean",
        "stdf_parametric_summaries",
        ["organization_id", "test_num", "mean"],
    )

    _enable_rls("stdf_parametric_summaries")


def downgrade():
    _disable_rls("stdf_parametric_summaries")
    op.drop_index("ix_stdf_psum_org_test_mean", table_name="stdf_parametric_summaries")
    op.drop_index("ix_stdf_psum_organization_id", table_name="stdf_parametric_summaries")
    op.drop_index("ix_stdf_psum_import_id", table_name="stdf_parametric_summaries")
    op.drop_table("stdf_parametric_summaries")

    _disable_rls("stdf_imports")
    op.drop_index("ix_stdf_imports_lot_id", table_name="stdf_imports")
    op.drop_index("ix_stdf_imports_org_created", table_name="stdf_imports")
    op.drop_index("ix_stdf_imports_organization_id", table_name="stdf_imports")
    op.drop_table("stdf_imports")

"""Backfill organization_id on the 10 schema-drifted tables, then RLS them.

Revision ID: 20260512_1400_0010
Revises: 20260512_1100_0009
Create Date: 2026-05-12 14:00:00.000000

Migration 0009 (A4 — RLS) skipped 10 tables whose SQLAlchemy models
declare `organization_id` but whose alembic-created tables don't have
that column. This migration brings the live schema into line with the
models and extends RLS coverage from 17 to 27 tenant-scoped tables —
the full set the A4 audit identified.

Tables (10) — each is followed by the parent FK we backfill from:

    api_keys           ← users.organization_id        (via user_id)
    calibrations       ← instruments.organization_id  (via instrument_id)
    custody_events     ← samples.organization_id      (via sample_id)
    recipe_approvals   ← recipes.organization_id      (via recipe_id)
    results            ← runs.organization_id         (via run_id)
    signatures         ← eln_entries.organization_id  (via eln_entry_id)
    spc_alerts         ← spc_series.organization_id   (via series_id)
    spc_points         ← spc_series.organization_id   (via series_id)
    wafers             ← samples.organization_id      (via sample_id)
    devices            ← wafers.organization_id       (via wafer_id) — depends on wafers
                                                                       being backfilled first

Per-table sequence
------------------
1. ALTER TABLE … ADD COLUMN organization_id UUID (initially nullable
   so the column add succeeds on tables with existing rows).
2. UPDATE … SET organization_id = (subquery from parent table).
3. ALTER COLUMN organization_id SET NOT NULL — once backfilled.
4. Add FK organization_id REFERENCES organizations(id) ON DELETE CASCADE.
5. Add index ix_<table>_organization_id.
6. ENABLE + FORCE RLS, CREATE POLICY tenant_isolation — same shape as 0009.

Wafers before devices
---------------------
`devices.wafer_id → wafers.id`, and we backfill devices from wafers.
So wafers must complete steps 1-5 before devices starts. They share
this migration; order in `TABLES` below is the canonical order.

Empty-DB safety
---------------
Every UPDATE is no-op on an empty table. Step 3 (SET NOT NULL) succeeds
trivially with zero rows. On a fresh-deploy DB the sequence is identical
to writing a from-scratch CREATE TABLE with NOT NULL — no special-case.

Existing-DB safety
------------------
On a DB with rows, the parent-table subquery resolves org_id for each
child row. Children with a stale FK (parent already deleted) get NULL
and would fail the SET NOT NULL — that's a real data-integrity problem
and we surface it loudly rather than silently dropping or guessing.
The deployment runbook for this migration is: clean up orphans
*before* running it. The migration message tells you which table.
"""

from alembic import op
import sqlalchemy as sa

revision = "20260512_1400_0010"
down_revision = "20260512_1100_0009"
branch_labels = None
depends_on = None


# (child_table, parent_table, fk_column_on_child) — order matters:
# `wafers` must precede `devices` because devices backfills from
# wafers.organization_id (which is itself added in this migration).
BACKFILL_PLAN: list[tuple[str, str, str]] = [
    ("api_keys", "users", "user_id"),
    ("calibrations", "instruments", "instrument_id"),
    ("custody_events", "samples", "sample_id"),
    ("recipe_approvals", "recipes", "recipe_id"),
    ("results", "runs", "run_id"),
    ("signatures", "eln_entries", "eln_entry_id"),
    ("spc_alerts", "spc_series", "series_id"),
    ("spc_points", "spc_series", "series_id"),
    ("wafers", "samples", "sample_id"),
    ("devices", "wafers", "wafer_id"),  # must come after wafers
]


GUC_NAME = "spectra.current_org_id"
ADMIN_VALUE = "admin"
POLICY_NAME = "tenant_isolation"


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def _table_has_org_column(bind, table: str) -> bool:
    result = bind.execute(
        sa.text(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema='public' AND table_name=:t "
            "AND column_name='organization_id'"
        ),
        {"t": table},
    ).scalar()
    return result is not None


def _policy_sql(table: str) -> str:
    predicate = (
        f"current_setting('{GUC_NAME}', true) = '{ADMIN_VALUE}'"
        f" OR organization_id::text = current_setting('{GUC_NAME}', true)"
    )
    return (
        f"CREATE POLICY {POLICY_NAME} ON {table}"
        f"  USING ({predicate})"
        f"  WITH CHECK ({predicate})"
    )


def upgrade():
    if not _is_postgres():
        return

    bind = op.get_bind()

    for child, parent, fk_col in BACKFILL_PLAN:
        if _table_has_org_column(bind, child):
            # Idempotent re-run: column already exists, skip the
            # ADD/UPDATE/SET NOT NULL phase and just (re-)apply RLS.
            pass
        else:
            # 1. ADD COLUMN (nullable so we can UPDATE existing rows).
            op.execute(f"ALTER TABLE {child} ADD COLUMN organization_id UUID")
            # 2. Backfill via the parent FK. The subquery returns at
            # most one row per child (parent.id is PK), so this is a
            # well-defined assignment.
            op.execute(
                f"UPDATE {child} c "
                f"SET organization_id = p.organization_id "
                f"FROM {parent} p "
                f"WHERE c.{fk_col} = p.id"
            )
            # 3. Confirm no rows were left NULL — if any are, the
            # parent rows are missing and the migration must abort
            # with a clear error rather than silently SET NULL or
            # picking a default org. Postgres ALTER COLUMN SET NOT
            # NULL does exactly this; we surface the count first so
            # the error message names the table.
            orphan_count = bind.execute(
                sa.text(f"SELECT count(*) FROM {child} WHERE organization_id IS NULL")
            ).scalar()
            if orphan_count:
                raise RuntimeError(
                    f"Cannot complete migration 0010: {child} has {orphan_count} "
                    f"row(s) with no resolvable organization_id (the parent "
                    f"{parent} row was missing). Clean these up in a maintenance "
                    f"window before re-running this migration."
                )
            # 4. SET NOT NULL.
            op.execute(f"ALTER TABLE {child} ALTER COLUMN organization_id SET NOT NULL")
            # 5. FK + index.
            op.execute(
                f"ALTER TABLE {child} "
                f"ADD CONSTRAINT fk_{child}_organization_id "
                f"FOREIGN KEY (organization_id) "
                f"REFERENCES organizations(id) ON DELETE CASCADE"
            )
            op.execute(f"CREATE INDEX ix_{child}_organization_id " f"ON {child} (organization_id)")

        # 6. RLS — same as migration 0009's pattern. Idempotent.
        op.execute(f"ALTER TABLE {child} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {child} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS {POLICY_NAME} ON {child}")
        op.execute(_policy_sql(child))


def downgrade():
    """Reverse migration: drop RLS, drop the columns we added.

    The column drop is destructive (it loses the backfilled
    organization_id values). A re-upgrade re-runs the backfill from
    the same parents, so the values are recoverable as long as
    parents still exist.
    """
    if not _is_postgres():
        return

    # Reverse order — devices first since it depends on wafers.
    for child, _parent, _fk in reversed(BACKFILL_PLAN):
        op.execute(f"DROP POLICY IF EXISTS {POLICY_NAME} ON {child}")
        op.execute(f"ALTER TABLE {child} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {child} DISABLE ROW LEVEL SECURITY")
        # Drop the index and FK before the column itself.
        op.execute(f"DROP INDEX IF EXISTS ix_{child}_organization_id")
        op.execute(f"ALTER TABLE {child} DROP CONSTRAINT IF EXISTS fk_{child}_organization_id")
        op.execute(f"ALTER TABLE {child} DROP COLUMN IF EXISTS organization_id")

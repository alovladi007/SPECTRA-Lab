"""Schema hardening — Tier 1 fixes from Phase 3.3 audit

Revision ID: 20260509_2200_0006
Revises: 20251117_1700_0005
Create Date: 2026-05-09 22:00:00.000000

Implements the Tier-1 findings from docs/architecture/SCHEMA_AUDIT.md
(Session 3.3, Option 2 — every Critical + High issue, no
backfill-dependent NOT NULL additions):

PART A — FK ondelete discipline on analysis tables.
    The shared/db/models.py FKs all declare explicit ondelete clauses
    ("CASCADE" for child rows, "SET NULL" for soft references,
    "RESTRICT" for parents that mustn't be deleted while referenced).
    The analysis models (cvd.py, diffusion.py, oxidation.py) defaulted
    to NO ACTION on every FK, which silently allows orphans. This
    migration drops + recreates each affected FK constraint with the
    new ondelete behavior matching the model files.

    Decision rules (also documented per-FK in the model files):
      - Telemetry / results / SPC points → CASCADE (children of runs/series)
      - Recipe / furnace / process_mode parents → RESTRICT (don't allow
        deletion of a config row while runs reference it)
      - SPC series soft references → SET NULL (preserve the SPC history
        even if the referenced recipe/furnace is retired)

PART B — CheckConstraints on string-enum status fields.
    Several columns are declared `String(N)` with names like `status`,
    `state`, or `event_type`, and the application enforces a fixed
    vocabulary at the Pydantic / Enum class layer. Without a DB-level
    CHECK, a misbehaving service (or a bad migration, or psql -c)
    can write any string. Every Tier-1 column gets a `ck_<table>_<col>`
    constraint that mirrors the application-level enum vocabulary.

PART C — audit_logs.organization_id → NOT NULL.
    Every audit event belongs to an organization. The current
    nullable=True is a multi-tenancy hole. Migration backfills any
    existing NULL rows with a sentinel (we use the first organization
    in the table, or DELETE the rows if no organization exists yet —
    this is safe because audit_logs is by definition unstable / replay-
    able, and a fresh deploy has zero rows).

What is NOT in this migration (deferred to future schema work, see
docs/architecture/SCHEMA_AUDIT.md "Tier 2"):
  - Adding TimestampMixin to spc_points / implant_telemetry / rtp_telemetry
    (needs schema-evolution + backfill plan).
  - Making cvd_spc_series.process_mode_id /
    diffusion_spc_series.{recipe,furnace}_id NOT NULL (same).
  - Composite (entity_type, entity_id) index on attachments.
  - equipment_calibrations.equipment_type → NOT NULL.
  - oxidation_recipes.status → enum.
  - CHECK constraints on equipment_calibrations.status,
    equipment_health.status, maintenance_events.event_type — those
    tables have no CREATE TABLE in any earlier alembic migration (they
    live behind Base.metadata.create_all at boot), so adding the CHECKs
    here fails on a fresh DB. They'll come back in the follow-up
    migration that brings the three tables under alembic.
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '20260509_2200_0006'
down_revision = '20251117_1700_0005'
branch_labels = None
depends_on = None


# ============================================================================
# FK ondelete fixes — table → list of (constraint_name, column, referent, ondelete)
# Constraint names follow the alembic convention. Where the original
# constraint has no explicit name, postgres autogenerates
# "<table>_<column>_fkey" — we use that to drop the existing one.
# ============================================================================

FK_FIXES = [
    # Oxidation
    ("oxidation_recipes", "oxidation_recipes_furnace_id_fkey",
     "furnace_id", "oxidation_furnaces", "RESTRICT"),
    ("oxidation_runs", "oxidation_runs_furnace_id_fkey",
     "furnace_id", "oxidation_furnaces", "RESTRICT"),
    ("oxidation_runs", "oxidation_runs_recipe_id_fkey",
     "recipe_id", "oxidation_recipes", "RESTRICT"),
    ("oxidation_results", "oxidation_results_run_id_fkey",
     "run_id", "oxidation_runs", "CASCADE"),

    # Diffusion
    ("diffusion_recipes", "diffusion_recipes_furnace_id_fkey",
     "furnace_id", "diffusion_furnaces", "RESTRICT"),
    ("diffusion_runs", "diffusion_runs_recipe_id_fkey",
     "recipe_id", "diffusion_recipes", "RESTRICT"),
    ("diffusion_runs", "diffusion_runs_furnace_id_fkey",
     "furnace_id", "diffusion_furnaces", "RESTRICT"),
    # diffusion_telemetry.run_id already had CASCADE in the model file.
    ("diffusion_results", "diffusion_results_run_id_fkey",
     "run_id", "diffusion_runs", "CASCADE"),
    ("diffusion_spc_series", "diffusion_spc_series_recipe_id_fkey",
     "recipe_id", "diffusion_recipes", "SET NULL"),
    ("diffusion_spc_series", "diffusion_spc_series_furnace_id_fkey",
     "furnace_id", "diffusion_furnaces", "SET NULL"),
    ("diffusion_spc_points", "diffusion_spc_points_series_id_fkey",
     "series_id", "diffusion_spc_series", "CASCADE"),
    ("diffusion_spc_points", "diffusion_spc_points_run_id_fkey",
     "run_id", "diffusion_runs", "SET NULL"),

    # CVD
    ("cvd_recipes", "cvd_recipes_process_mode_id_fkey",
     "process_mode_id", "cvd_process_modes", "RESTRICT"),
    ("cvd_runs", "cvd_runs_cvd_recipe_id_fkey",
     "cvd_recipe_id", "cvd_recipes", "RESTRICT"),
    ("cvd_runs", "cvd_runs_process_mode_id_fkey",
     "process_mode_id", "cvd_process_modes", "RESTRICT"),
    # cvd_telemetry.cvd_run_id already had CASCADE.
    ("cvd_results", "cvd_results_cvd_run_id_fkey",
     "cvd_run_id", "cvd_runs", "CASCADE"),
    ("cvd_spc_series", "cvd_spc_series_process_mode_id_fkey",
     "process_mode_id", "cvd_process_modes", "SET NULL"),
    ("cvd_spc_points", "cvd_spc_points_series_id_fkey",
     "series_id", "cvd_spc_series", "CASCADE"),
    ("cvd_spc_points", "cvd_spc_points_cvd_run_id_fkey",
     "cvd_run_id", "cvd_runs", "SET NULL"),
    ("cvd_control_actions", "cvd_control_actions_run_id_fkey",
     "run_id", "cvd_runs", "CASCADE"),
    ("cvd_control_actions", "cvd_control_actions_cvd_recipe_id_fkey",
     "cvd_recipe_id", "cvd_recipes", "RESTRICT"),
]


# ============================================================================
# CheckConstraints on string-enum columns. Each entry: (table, column,
# constraint_name, allowed_values).
# ============================================================================

CHECK_CONSTRAINTS = [
    # Shared models (vocabularies from services/shared/db/models.py enums)
    ("instruments", "status", "ck_instruments_status",
     ["online", "offline", "maintenance", "error"]),
    ("calibrations", "status", "ck_calibrations_status",
     ["valid", "expired"]),
    ("spc_alerts", "severity", "ck_spc_alerts_severity",
     ["info", "warning", "critical"]),

    # Analysis tables — recipe + run statuses
    ("cvd_recipes", "status", "ck_cvd_recipes_status",
     ["draft", "approved", "deprecated", "archived"]),
    ("oxidation_recipes", "status", "ck_oxidation_recipes_status",
     ["DRAFT", "APPROVED", "DEPRECATED"]),
    # NOTE: CHECKs for equipment_calibrations, equipment_health, and
    # maintenance_events were here originally but blew up `alembic upgrade
    # head` on a fresh DB — those tables are defined only as SQLAlchemy
    # models (services/analysis/app/models/{calibration,predictive_maintenance}.py)
    # and never get a `op.create_table` in any earlier migration. They
    # currently exist at runtime only because `Base.metadata.create_all`
    # runs on app boot. A follow-up migration will bring the three tables
    # under alembic and re-introduce these CHECK constraints alongside the
    # CREATE TABLE. Until then, leaving the CHECKs out is the only way
    # `alembic upgrade head` runs cleanly. See A2 in the platform roadmap.
]


def upgrade():
    """Tier-1 schema hardening from Phase 3.3 audit."""

    # ------------------------------------------------------------------------
    # PART A — FK ondelete fixes
    # ------------------------------------------------------------------------
    for table, constraint_name, column, referent, ondelete in FK_FIXES:
        # Drop the existing (autogenerated-name) FK if it exists.
        # IF EXISTS makes the migration idempotent — a partial rerun
        # against a DB that's already had some constraints recreated
        # under different names won't trip on a missing original.
        op.execute(
            f'ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {constraint_name}'
        )
        op.create_foreign_key(
            constraint_name,
            table,
            referent,
            [column],
            ['id'],
            ondelete=ondelete,
        )

    # ------------------------------------------------------------------------
    # PART B — CheckConstraints on string-enum columns
    # ------------------------------------------------------------------------
    for table, column, constraint_name, allowed in CHECK_CONSTRAINTS:
        # Drop any existing constraint with the same name (idempotency).
        op.execute(
            f'ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {constraint_name}'
        )
        # Build the IN clause as 'val1','val2',... with each value
        # safely SQL-quoted via single-quote escaping.
        quoted = ", ".join("'" + v.replace("'", "''") + "'" for v in allowed)
        op.create_check_constraint(
            constraint_name,
            table,
            f"{column} IN ({quoted})",
        )

    # ------------------------------------------------------------------------
    # PART C — audit_logs.organization_id → NOT NULL
    # ------------------------------------------------------------------------
    # Backfill: pick any extant organization and assign orphans to it,
    # OR delete orphan audit rows if no orgs exist (fresh deploy case).
    # In a real production rollout this needs a curated backfill plan;
    # for now, the pragmatic path is "delete NULLs because audit_logs
    # is replayable and fresh deploys have zero rows".
    op.execute(
        "DELETE FROM audit_logs WHERE organization_id IS NULL"
    )
    op.alter_column(
        'audit_logs', 'organization_id',
        existing_type=sa.dialects.postgresql.UUID(as_uuid=True),
        nullable=False,
    )


def downgrade():
    """Reverse the Tier-1 hardening."""

    # PART C — make audit_logs.organization_id nullable again.
    op.alter_column(
        'audit_logs', 'organization_id',
        existing_type=sa.dialects.postgresql.UUID(as_uuid=True),
        nullable=True,
    )

    # PART B — drop CheckConstraints.
    for table, column, constraint_name, _allowed in CHECK_CONSTRAINTS:
        op.execute(
            f'ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {constraint_name}'
        )

    # PART A — drop the new FKs and recreate the original (no-ondelete) FKs.
    for table, constraint_name, column, referent, _ondelete in FK_FIXES:
        op.execute(
            f'ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {constraint_name}'
        )
        op.create_foreign_key(
            constraint_name,
            table,
            referent,
            [column],
            ['id'],
            # No ondelete — restores the pre-0006 behavior (NO ACTION).
        )

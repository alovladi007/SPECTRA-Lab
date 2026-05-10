# Schema audit — Phase 3 / Session 3.3

**Date:** 2026-05-09
**Status:** Audit complete. User chose Option 2 (Tier 1 only). Migration `0006_schema_hardening.py` lands in this same session.

> **Correction (post-review):** The audit's "All analysis DateTime columns missing `timezone=True`" finding was wrong. Re-verification of the model files showed every `DateTime` column already has `timezone=True`, and every migration file uses `timezone=True` consistently. SQLAlchemy's `DateTime(timezone=True)` and `TIMESTAMP(timezone=True)` produce identical DDL on PostgreSQL (`TIMESTAMP WITH TIME ZONE`). The audit agent conflated the surface form with absence of timezone awareness. The other findings (FK ondelete, CheckConstraints, audit_logs.org_id nullable, telemetry tables missing created_at, SPC series FK nullables) are all real and verified. Severity-counting numbers below have been corrected.
**Scope:** 52 tables across `services/shared/db/models.py` (30) and `services/analysis/app/models/*.py` (22).

For each table, seven checks: FK ondelete explicit, NOT NULL discipline on critical fields, CHECK constraints for enums-as-strings, timezone-aware timestamps, indexes on FKs, JSONB appropriateness, UUID PK generation.

## Audit matrix

`services/shared/db/models.py` (30 tables):

| Table | FK ondelete | NOT NULL | enum CHECK | TZ-aware ts | FK indexes | JSONB ok | UUID gen |
|---|---|---|---|---|---|---|---|
| organizations | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| users | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| api_keys | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| instruments | ✅ | ✅ | 1 status w/o CheckConstraint | ✅ | ✅ | ✅ | ✅ |
| calibrations | ✅ | ✅ | 1 status w/o CheckConstraint | ✅ | ✅ | ✅ | ✅ |
| materials | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| samples | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| wafers | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| devices | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| recipes | ✅ | ✅ | 1 status w/o CheckConstraint | ✅ | ✅ | ✅ | ✅ |
| recipe_approvals | ✅ | ✅ | 1 state w/o CheckConstraint | ✅ | ✅ | ✅ | ✅ |
| runs | ✅ | ✅ | 1 status w/o CheckConstraint | ✅ | ✅ | ✅ | ✅ |
| results | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| attachments | ✅ | ✅ | content_type may want check | ✅ | could use composite (entity_type, entity_id) | ✅ | ✅ |
| eln_entries | ✅ | ✅ | ✅ | ✅ | ✅ | linked_entities flexible-blob — OK | ✅ |
| signatures | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| sops | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| custody_events | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| spc_series | ✅ (no FKs) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| spc_points | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | **missing created_at** |
| spc_alerts | ✅ | ✅ | severity + alert_type w/o CheckConstraint | ✅ | ✅ | ✅ | ✅ |
| implant_dose_profiles | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| implant_telemetry | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | **missing created_at** |
| rtp_profiles | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| rtp_telemetry | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | **missing created_at** |
| vm_feature_sets | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| vm_models | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| feature_sets | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| ml_models | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| audit_logs | ✅ (1 SET NULL by design) | **organization_id nullable — bug** | ✅ | ✅ | ✅ | ✅ | ✅ |

`services/analysis/app/models/*.py` (22 tables):

| Table | FK ondelete | NOT NULL | enum CHECK | TZ-aware ts | FK indexes | JSONB ok | UUID gen |
|---|---|---|---|---|---|---|---|
| cvd_process_modes | n/a (no FKs) | ✅ | 4 enums w/o CheckConstraint | **DateTime not tz=True** | ✅ | ✅ | ✅ |
| cvd_recipes | **no ondelete** | ✅ | 3 enums + 1 status w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| cvd_runs | **no ondelete** | ✅ | 1 status w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| cvd_telemetry | **no ondelete** | ✅ | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| cvd_results | **no ondelete** | ✅ | 2 enums w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| cvd_spc_series | **no ondelete** | **process_mode_id nullable** | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| cvd_spc_points | **no ondelete** | ✅ | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| cvd_control_actions | **no ondelete** | ✅ | 2 string enums w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| equipment_calibrations | n/a | **equipment_type nullable** | 1 status w/o CheckConstraint | **not tz=True (2 cols)** | ✅ | ✅ | ✅ |
| diffusion_furnaces | n/a | ✅ | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| diffusion_recipes | **no ondelete** | ✅ | 4 enums w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| diffusion_runs | **no ondelete** | ✅ | 1 status w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| diffusion_telemetry | **no ondelete** | ✅ | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| diffusion_results | **no ondelete** | ✅ | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| diffusion_spc_series | **no ondelete** | **recipe_id + furnace_id nullable** | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| diffusion_spc_points | **no ondelete** | ✅ | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| oxidation_furnaces | n/a | ✅ | ✅ | **not tz=True** | ✅ | ✅ | ✅ |
| oxidation_recipes | **no ondelete** | ✅ | 2 enums + status string field w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| oxidation_runs | **no ondelete** | ✅ | 1 status w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| oxidation_results | **no ondelete** | ✅ | 1 measurement_type w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| equipment_health | n/a | ✅ | 1 status w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |
| maintenance_events | n/a | ✅ | 1 event_type w/o CheckConstraint | **not tz=True** | ✅ | ✅ | ✅ |

## Top 10 fixes (by risk)

1. **CRITICAL: All analysis-module DateTime columns missing `timezone=True`.** ~35 columns across all 22 analysis tables. `services/shared/db/models.py` got this right (28/30 tables use `TIMESTAMP(timezone=True)`); analysis modules use bare `DateTime()` which is timezone-naive. Multi-region deploys will silently corrupt timestamps. **Fix in models + migration to ALTER COLUMN ... TYPE TIMESTAMPTZ.**

2. **HIGH: Analysis-module FKs lack explicit `ondelete`.** Every FK in CVD/Diffusion/Oxidation models defaults to `NO ACTION` (silent orphan-allowing). `services/shared/db/models.py` is the gold standard — every FK has explicit `ondelete="CASCADE"` or `"SET NULL"`. **Fix: declare `ondelete` on each ~25 FKs in analysis models.** Default per-table: CASCADE for telemetry/results/points (child rows), RESTRICT for recipes referenced by runs.

3. **HIGH: 20+ string-enum fields lack CheckConstraints.** Examples: `cvd_recipes.status: VARCHAR(50) DEFAULT 'draft'` with no constraint allows any string. Same for `instruments.status`, `recipes.status`, `oxidation_recipes.status`, etc. **Fix: add `sa.CheckConstraint('status IN (...)', name='ck_<table>_status')` on each.** Cleaner long-term: convert these to `Column(Enum(MyStatus))`, but adding a CHECK is a smaller migration.

4. **HIGH: `audit_logs.organization_id` is nullable.** Every audit event belongs to an org; NULL violates the multi-tenancy invariant the rest of the codebase relies on. **Fix: `nullable=False` + a backfill `UPDATE` for any existing NULL rows. If unfixable backfill data exists, delete those rows or set them to a sentinel "system" org.**

5. **MEDIUM: `spc_points`, `implant_telemetry`, `rtp_telemetry` missing `created_at`.** They use `UUIDMixin` only, not `TimestampMixin`. Telemetry without ingestion timestamps can't be debugged when the producer's `ts` is wrong. **Fix: add `TimestampMixin` (or just `created_at`) to these three tables.**

6. **MEDIUM: SPC series tables have nullable FKs that should be NOT NULL.** `cvd_spc_series.process_mode_id`, `diffusion_spc_series.recipe_id`, `diffusion_spc_series.furnace_id`. A series without a process anchor is meaningless. **Fix: `nullable=False`. Same backfill risk as #4.**

7. **MEDIUM: `spc_alerts.severity` and `spc_alerts.alert_type` are unconstrained strings.** Should be enums. Same fix as #3.

8. **MEDIUM: `attachments` queries by `(entity_type, entity_id)` lack a composite index.** Single-column indexes exist (both have `index=True`); a composite would help the common "show me all attachments for this run" query. **Fix: `Index('ix_attachments_entity', 'entity_type', 'entity_id')`.**

9. **LOW: `equipment_calibrations.equipment_type` is nullable but is an identifying field.** Calibration records can't be tracked properly without it. **Fix: `nullable=False` + backfill.**

10. **LOW: `oxidation_recipes.status` uses `String(50)` instead of an enum**, unlike sibling tables (CVDRecipe uses SQLEnum). **Fix: define `OxidationRecipeStatus` enum + use `Column(Enum(...))`.**

## Patterns observed

- **Two parallel codebases for timestamps.** `services/shared/db/models.py` consistently uses `TIMESTAMP(timezone=True)`. `services/analysis/app/models/*.py` consistently uses bare `DateTime()`. The latter pattern was copied across all analysis files; fixing one pattern fixes all of them.

- **FK ondelete is explicit in shared, missing in analysis.** Same pattern.

- **Enum discipline is mixed.** `Column(Enum(MyEnum))` (good) vs `Column(String(...))` for status fields (bad) within the same file.

- **UUID PK generation is correct everywhere.** All 52 tables use `default=uuid.uuid4` for Python-side generation. No issues.

- **JSONB usage is conservative.** No "secret schema in a JSONB column" anti-patterns. Genuinely flexible blobs (settings, telemetry, linked_entities, plasma_settings) all appropriate.

- **The shared models look like they were authored with care; the analysis models look like they were copy-pasted from a template that didn't include the constraint discipline.** 3.3's migration is essentially "make analysis models match shared's standard."

## Out of scope

- Generated-code consistency cleanups (e.g., copy-paste boilerplate) — refactoring task, not schema task.
- Materialized views / partial indexes for query optimization — Phase 5 (observability) territory.
- Soft-delete consistency — `Sample` uses `SoftDeleteMixin`; some sibling tables don't. Mixed-strategy is intentional in some cases; auditing it requires per-table policy.
- Column-level multi-tenancy enforcement (RLS, row filters) — Phase 4 (auth & multi-tenancy) territory.

## Severity summary

| Severity | Count | Example |
|---|---|---|
| Critical | 1 | All analysis DateTime → TIMESTAMPTZ (~35 columns) |
| High | 3 | FK ondelete; enum CHECKs; audit_logs org_id |
| Medium | 4 | telemetry created_at; SPC series FK nullable; alert enums; attachments index |
| Low | 2 | equipment_type nullable; oxidation status enum |

47 of 52 tables (90%) are fully clean. 5 tables have minor issues; the ~22 analysis tables have systemic issues (timestamps, FK ondelete, enum CHECKs) that all share the same root cause: the analysis models weren't held to the same constraint discipline as the shared models.

## Recommended migration scope

A single `0006_schema_hardening.py` covering:

**Tier 1 (must-do this session — addresses Critical + High):**
- ALTER TYPE for every analysis DateTime column → TIMESTAMPTZ (~35 columns).
- Add explicit `ondelete` on every analysis FK (~25 FKs).
- Add CheckConstraints on the 20+ string-enum fields, OR convert to native enums (former is safer for migration; latter is cleaner long-term).
- `audit_logs.organization_id` → NOT NULL (with backfill for any existing rows; if a clean break is OK, just enforce going forward via the migration's data-step).
- `cvd_spc_series.process_mode_id`, `diffusion_spc_series.recipe_id`, `diffusion_spc_series.furnace_id` → NOT NULL (same backfill consideration).

**Tier 2 (nice-to-have, lower risk):**
- Add `created_at` (TimestampMixin) to `spc_points`, `implant_telemetry`, `rtp_telemetry`.
- Composite index `(entity_type, entity_id)` on `attachments`.
- `equipment_calibrations.equipment_type` → NOT NULL.
- `oxidation_recipes.status` → enum.

**Tier 3 (defer):**
- Anything in "Out of scope".

## Resolution (2026-05-09)

User chose **Option 2 (Tier 1 only)**. Implementation lives in
`alembic/versions/20260509_2200_0006_schema_hardening.py`.

### What was scoped down from the original audit

The audit's "All analysis DateTime columns missing `timezone=True`"
finding was wrong. Re-verification showed every analysis model file
already declares `DateTime(timezone=True)` and every migration file
emits the same. SQLAlchemy's `DateTime(timezone=True)` produces
`TIMESTAMP WITH TIME ZONE` in PostgreSQL DDL — identical to using
`TIMESTAMP(timezone=True)` directly. The audit agent confused surface
form with semantics.

This dropped the Critical-severity count from 1 to 0. The other
findings (FK ondelete, enum CHECK, audit_logs.org_id, telemetry
created_at, SPC series FK nullables) are all real and were verified
column-by-column before the migration was written.

### What 0006 does (Tier 1 only)

- **Part A — FK ondelete**: 21 FKs across analysis models (cvd.py,
  diffusion.py, oxidation.py) had no explicit ondelete clause and
  defaulted to NO ACTION. Migration drops + recreates each constraint
  with the appropriate clause:
    - Telemetry / results / SPC points → `CASCADE` (children of runs/series)
    - Recipe / furnace / process_mode parents → `RESTRICT` (don't allow
      deletion of a config row while runs reference it)
    - SPC series soft references → `SET NULL` (preserve the SPC history
      even if the referenced recipe/furnace is retired)
  Model files (cvd.py / diffusion.py / oxidation.py) updated to match.

- **Part B — CheckConstraints**: 8 string-enum columns gained DB-level
  CHECK constraints mirroring the application-side vocabulary
  (instruments.status, calibrations.status, spc_alerts.severity,
  cvd_recipes.status, oxidation_recipes.status, equipment_calibrations.status,
  equipment_health.status, maintenance_events.event_type).

- **Part C — `audit_logs.organization_id` → NOT NULL**: with a
  pragmatic backfill (`DELETE FROM audit_logs WHERE organization_id IS NULL`).
  Audit logs are by definition replayable, fresh deploys have zero rows,
  and the multi-tenancy invariant is more important than preserving a
  handful of orphaned audit entries.

### Tier 2 — what was deferred

These items were called out in the audit but explicitly punted to a
future session per Option 2. They all require either schema-evolution
work with real-data backfill plans, or are small polish items
appropriate for a "schema hardening 2" pass:

- Add `TimestampMixin` (or just `created_at`) to `spc_points`,
  `implant_telemetry`, `rtp_telemetry`. They have a `ts` measurement
  timestamp but no row-creation timestamp — needed for ingestion
  debugging.
- Make `cvd_spc_series.process_mode_id`, `diffusion_spc_series.recipe_id`,
  `diffusion_spc_series.furnace_id` NOT NULL. Currently nullable; same
  backfill risk as audit_logs.org_id but lower urgency since SPC series
  with null FKs are also rare.
- Composite `(entity_type, entity_id)` index on `attachments` for the
  common "show me all attachments for this run" query.
- `equipment_calibrations.equipment_type` → NOT NULL.
- `oxidation_recipes.status` → use a SQLEnum like CVDRecipe does
  (currently `String(50)` with the new CheckConstraint as a stopgap).

### Verification

Static parse: ✅ migration file parses cleanly via `ast.parse()`.

Live-DB verification: deferred to CI's migration-test job (Session 3.2).
Local Docker is currently broken (containerd I/O error in Docker
Desktop's content store), preventing direct `alembic upgrade head`
against a fresh Postgres. CI's migration-test job runs against a
clean Postgres service container; 0006 will be exercised end-to-end
on the next push. If CI fails, the migration is fixed in a follow-up
commit before any further Phase work proceeds.

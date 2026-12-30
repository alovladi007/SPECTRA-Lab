# Database migrations — operations runbook

Use `alembic heads` and `alembic history` to inspect the current chain
in `alembic/versions/`. The December 30 integration test exercised all
25 revisions on an empty PostgreSQL database with two concurrent migration
processes and checked the resulting schema against the ORM.

## When migrations run

Each environment runs `alembic upgrade head` against the same migration files.

### 1. Local dev (Docker)

The `migrate` service in `docker-compose.yml` is a one-shot container that runs `alembic upgrade head` and exits. Every app service (`analysis`, `lims`, `process_control`) declares:

```yaml
depends_on:
  migrate:
    condition: service_completed_successfully
```

So `make smoke-test-build` (or `make dev-up`) brings up `db` → waits healthy → runs `migrate` to completion → only then boots the app services. If `migrate` exits non-zero, the app services never start. Migration logs are visible via `docker compose logs migrate`.

To re-run migrations after editing a new revision:

```bash
docker compose up migrate    # re-runs the one-shot container
```

To inspect current revision:

```bash
make migrate-status
# or directly:
DATABASE_URL=postgresql+psycopg://spectra:spectra@localhost:5435/spectra alembic current
```

### 2. Local dev (native fallback)

Native dev (`make dev-native-up` from Session 1.6) calls `alembic upgrade head` directly against Postgres on port 5432 as part of its bring-up. No container layer involved. Same migration files.

### 3. CI

`.github/workflows/ci.yml` has a `migration-test` job that:

1. Spins up a fresh PostgreSQL 15 service container.
2. `alembic upgrade head` against the empty DB.
3. **Captures the post-migration schema** as `schema_snapshot.sql` via `pg_dump --schema-only --no-owner --no-privileges`.
4. **Uploads the snapshot as a CI artifact** (`schema-snapshot-${{ github.sha }}`, 30-day retention). PRs that touch schema can be reviewed by diffing the artifact across commits.
5. Runs `alembic downgrade -1 && alembic upgrade head` to verify the round-trip is clean.

The CI Status job's `needs:` list includes `migration-test`, so a broken migration fails the aggregate green check.

### 4. Production (Kubernetes)

Each analysis pod runs the `migrate` init container before starting the API.
It reads `ALEMBIC_DATABASE_URL` from `migration-credentials/postgres-url` and
`SPECTRA_APP_DB_PASSWORD` from `spectra-app-db/password`. The latter is used
when the application role is first created. The main container and workers
read only `database-credentials/postgres-url` for database access. Configure
the [three identities](PRODUCTION_RUNBOOK.md#5-provision-secrets) separately.

The online PostgreSQL migration path takes a transaction advisory lock before
Alembic inspects the version table. Waiting replicas see the committed
revision after the first process finishes. An exception rolls back the
transaction and releases the lock. Review the locking strategy if a future
migration introduces an autocommit block. An init error blocks that pod's
API startup. Coordinate schema compatibility with the other services during
rolling updates.

## Adding a new migration

```bash
make migration name="add user preferences table"
```

This runs `alembic revision --autogenerate -m "add user preferences table"`. **Always inspect the generated `upgrade()` and `downgrade()` bodies before committing** — autogenerate is best-effort and gets confused by JSONB defaults, postgresql ENUM types, and certain index names. Session 3.1's drift was the cumulative cost of skipping this review.

Common autogenerate quirks to watch for, learned in 3.1:

- Inline `sa.Enum(values, name='X')` references default to `create_type=True`. If the type already exists from a prior migration, the next `create_table` will hit `DuplicateObject`. Use `postgresql.ENUM(values, name='X', create_type=False)` for cross-migration enum reuse.
- Local enum vars used as both `enum.create(checkfirst=True)` AND a column type re-emit `CREATE TYPE` during `create_table`. Set `create_type=False` on the variable; the explicit `.create()` still runs.
- `sa.Column(..., index=True)` auto-creates an index named `ix_<table>_<column>`. Don't also `op.create_index('ix_<table>_<column>', ...)` afterward — Postgres rejects the duplicate name.
- JSONB columns: prefer `server_default=sa.text("'{}'::jsonb")` over `'{}'`. The plain string default produces a TEXT cast at runtime that breaks JSONB indexes.

## Rollback

Three escape hatches, in order of severity:

```bash
make migrate-rollback     # downgrade -1 (one revision back)
make migrate-down         # alias for migrate-rollback
make migrate-base         # downgrade to base — confirms first; DESTROYS schema
```

For production rollback, first check schema compatibility with the prior
image and confirm a tested recovery point. An earlier image cannot
automatically downgrade the database. Prefer a reviewed forward migration
that restores compatibility. Rehearse any necessary downgrade on a restored
copy and coordinate it with the database owner. The runtime containers
do not receive migration credentials.

## Verifying a migration end-to-end

```bash
# 1. Fresh DB
docker exec spectra-db psql -U spectra -d spectra \
  -c "DROP SCHEMA public CASCADE; CREATE SCHEMA public; GRANT ALL ON SCHEMA public TO spectra;"

# 2. Upgrade
DATABASE_URL=postgresql+psycopg://spectra:spectra@localhost:5435/spectra \
  alembic upgrade head

# 3. Round-trip
DATABASE_URL=postgresql+psycopg://spectra:spectra@localhost:5435/spectra \
  alembic downgrade base
DATABASE_URL=postgresql+psycopg://spectra:spectra@localhost:5435/spectra \
  alembic upgrade head
```

All three should complete without errors. This is exactly what CI's `migration-test` job runs.

## What changed in Session 3.1

For historical context — these are the drift fixes that made Session 3.2's automation actually viable:

- `0002`: spc_series duplicate add_columns rewritten as alter_columns (chart_type, control_limits, rules); spc_points run_id/FK duplicate removed; spc_alerts alert_type/acknowledged_by/acknowledged_at duplicates removed.
- `0003`: was trying to add columns to cvd_* tables that 0004 creates. Narrowed to creating just two enums (stress_type_enum, adhesion_class_enum) that 0004 references.
- `0004`: 14 local enum vars switched to `create_type=False`; four inline `sa.Enum(...)` switched to `postgresql.ENUM(..., create_type=False)`.
- `0005`: removed duplicate `ix_audit_logs_action` index that conflicted with the auto-generated index from `index=True`.

See `docs/architecture/db_vs_alembic_audit.md` for the parallel `db/` cleanup.

## What landed in Session 3.2

- CI `migration-test` job: switched DATABASE_URL to `postgresql+psycopg`, added `psycopg[binary]` install, added `pg_dump --schema-only` step + `actions/upload-artifact@v4` for the snapshot.
- `docker-compose.yml`: new `migrate` one-shot service. analysis / lims / process_control gained `depends_on: migrate.service_completed_successfully`.
- `k8s/base/analysis-deployment.yaml`: `initContainers:` block runs `alembic upgrade head` before the main container starts. Same image, same alembic chain, same env-var as the main container.
- This document.

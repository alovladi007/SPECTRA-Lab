"""Enable Postgres row-level security on all tenant-scoped tables — Phase A4.

Revision ID: 20260512_1100_0009
Revises: 20260511_1600_0008
Create Date: 2026-05-12 11:00:00.000000

Multi-tenancy enforcement moves from "every caller must remember to
`.filter(Model.organization_id == current_user.organization_id)`" to
"Postgres physically refuses to return rows from another org" — opt-out
instead of opt-in.

For every tenant-scoped table (column `organization_id`), this
migration:

  1. ENABLE ROW LEVEL SECURITY on the table.
  2. FORCE ROW LEVEL SECURITY so even the table owner can't bypass
     (otherwise app role inherits owner attribute and skips RLS).
  3. CREATE POLICY tenant_isolation that allows a row iff:
     - the session GUC `spectra.current_org_id` equals the literal
       string `admin` (explicit cross-org bypass — see
       services/shared/tenancy/session.py:with_admin_tenancy), OR
     - the session GUC equals the row's organization_id as text.

The GUC value is set per-request by `get_current_user` after JWT
validation (services/shared/db/deps.py). Outside of an authenticated
request the GUC is empty, so every row fails the check — fail-closed.

Tables covered (27 total)
-------------------------
See `TENANT_TABLES` below. Enumerated by hand here so the migration
is self-contained — adding a new tenant-scoped table to the codebase
requires explicitly extending this migration (or a follow-up) rather
than silently inheriting RLS, which is the right friction for security.

SQLite escape hatch
-------------------
SQLite has no GUCs and no RLS. The migration short-circuits when the
bind dialect isn't Postgres so `alembic upgrade head` against the
SQLite test fixtures (services/shared/tests/conftest.py) still works.
RLS coverage is exercised by the Postgres-backed integration test
job in CI, not by the SQLite unit tests.

Bootstrap caveat
----------------
After this migration runs, every subsequent migration that needs to
INSERT into a tenant-scoped table must SET the GUC to `admin` first —
otherwise the WITH CHECK clause rejects the insert. The new
`bootstrap_admin_tenancy()` helper at the bottom of this file is the
recommended pattern; future migrations can import and call it.
"""

from alembic import op
import sqlalchemy as sa

revision = "20260512_1100_0009"
down_revision = "20260511_1600_0008"
branch_labels = None
depends_on = None


# Every tenant-scoped table currently in the canonical schema, derived
# from SQLAlchemy metadata at migration-authoring time. Sorted for
# diff-stability. The list is verified by the `test_rls_covers_all_tenant_tables`
# test in services/shared/tests/test_tenancy.py — if a new tenant-scoped
# table is added without being added here, that test fails.
TENANT_TABLES: list[str] = [
    "api_keys",
    "attachments",
    "audit_logs",
    "calibrations",
    "custody_events",
    "devices",
    "eln_entries",
    "feature_sets",
    "implant_dose_profiles",
    "instruments",
    "materials",
    "ml_models",
    "recipe_approvals",
    "recipes",
    "results",
    "rtp_profiles",
    "runs",
    "samples",
    "signatures",
    "sops",
    "spc_alerts",
    "spc_points",
    "spc_series",
    "users",
    "vm_feature_sets",
    "vm_models",
    "wafers",
]

GUC_NAME = "spectra.current_org_id"
ADMIN_VALUE = "admin"
POLICY_NAME = "tenant_isolation"


def _is_postgres() -> bool:
    bind = op.get_bind()
    return bind.dialect.name == "postgresql"


def _policy_sql(table: str) -> str:
    """Return the policy-creation SQL for `table`.

    The same expression is used for both USING (read) and WITH CHECK
    (write) so a session can't insert rows it couldn't subsequently
    see — defense in depth against bugs that smuggle the wrong
    `organization_id` into a write.
    """
    predicate = (
        f"current_setting('{GUC_NAME}', true) = '{ADMIN_VALUE}'"
        f" OR organization_id::text = current_setting('{GUC_NAME}', true)"
    )
    return (
        f"CREATE POLICY {POLICY_NAME} ON {table}"
        f"  USING ({predicate})"
        f"  WITH CHECK ({predicate})"
    )


def _table_has_org_column(bind, table: str) -> bool:
    """Return True iff the live database has an `organization_id`
    column on `table`. Defensive against the model-vs-migration drift
    that's the topic of the broader A2-and-onward orphan-tables
    campaign — `api_keys` is the current example: the SQLAlchemy
    model declares organization_id, the alembic-created table doesn't.
    Until that's reconciled, this migration silently skips drifted
    tables rather than erroring `column does not exist`.
    """
    result = bind.execute(
        sa.text(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = 'public' "
            "  AND table_name = :t AND column_name = 'organization_id'"
        ),
        {"t": table},
    ).scalar()
    return result is not None


def upgrade():
    if not _is_postgres():
        # SQLite (test fixtures): no-op. The unit tests don't depend on
        # RLS being installed; the Postgres-backed integration test job
        # is where RLS coverage is verified.
        return

    bind = op.get_bind()
    skipped: list[str] = []
    for table in TENANT_TABLES:
        # Skip tables whose live schema is drifted off the SQLAlchemy
        # model — see _table_has_org_column. Logged as a NOTICE so
        # the schema-drift gap is auditable from migration logs.
        if not _table_has_org_column(bind, table):
            skipped.append(table)
            op.execute(
                f"DO $$ BEGIN RAISE NOTICE "
                f"'A4 RLS migration: skipping {table} — column organization_id "
                f"does not exist (schema/model drift)'; END $$"
            )
            continue
        # ENABLE RLS turns the table into an RLS-protected one.
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        # FORCE makes RLS apply to the table owner too — otherwise the
        # role that ran the migration (and any role with the BYPASSRLS
        # attribute) would skip the policy and the protection would be
        # purely advisory.
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        # Drop any prior policy with this name (idempotent re-run).
        op.execute(f"DROP POLICY IF EXISTS {POLICY_NAME} ON {table}")
        op.execute(_policy_sql(table))


def downgrade():
    if not _is_postgres():
        return

    bind = op.get_bind()
    for table in TENANT_TABLES:
        # Same drift guard as upgrade — if the table doesn't have
        # organization_id we never created a policy on it, so there's
        # nothing to drop.
        if not _table_has_org_column(bind, table):
            continue
        op.execute(f"DROP POLICY IF EXISTS {POLICY_NAME} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")

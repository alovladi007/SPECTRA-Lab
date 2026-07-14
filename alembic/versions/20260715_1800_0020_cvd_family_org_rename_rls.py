"""0020 — cvd/diffusion/oxidation/calibration/pdm tenant isolation (Phase 2.2b)

22 tables carried their org column as ``org_id`` — RLS was never applied to
them and every org-scoping convention in the platform (OrgSession, the RLS
policies, migration 0010/0019 patterns) keys on ``organization_id``, so they
were isolated only by hand-written WHERE clauses in router code.

This migration:
1. renames ``org_id`` -> ``organization_id`` on all 22 tables (pure RENAME —
   indexes and constraints follow automatically; the Python models keep the
   ``org_id`` attribute mapped onto the new column name, so no code churn);
2. adds the GUC-stamping DEFAULT so inserts under get_tenant_db are
   auto-attributed;
3. enables FORCEd RLS with the standard tenant_isolation policy.

Routers for these families move onto get_tenant_db in the same PR — with
FORCEd RLS and the NOBYPASSRLS app role, a session without the org GUC sees
zero rows (fail-closed), so the dependency swap and this migration land
together.

Revision ID: 20260715_1800_0020
Revises: 20260715_1400_0019
"""

from typing import Sequence, Union

from alembic import op

revision: str = "20260715_1800_0020"
down_revision: Union[str, Sequence[str], None] = "20260715_1400_0019"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

GUC = "spectra.current_org_id"
ADMIN = "admin"

TABLES = [
    # cvd (8)
    "cvd_control_actions",
    "cvd_process_modes",
    "cvd_recipes",
    "cvd_results",
    "cvd_runs",
    "cvd_spc_points",
    "cvd_spc_series",
    "cvd_telemetry",
    # diffusion (7)
    "diffusion_furnaces",
    "diffusion_recipes",
    "diffusion_results",
    "diffusion_runs",
    "diffusion_spc_points",
    "diffusion_spc_series",
    "diffusion_telemetry",
    # oxidation (4)
    "oxidation_furnaces",
    "oxidation_recipes",
    "oxidation_results",
    "oxidation_runs",
    # calibration + predictive maintenance (3)
    "equipment_calibrations",
    "equipment_health",
    "maintenance_events",
]


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    for t in TABLES:
        op.alter_column(t, "org_id", new_column_name="organization_id")
    if not _is_postgres():
        return
    # Column-derived index names must follow the rename (PG keeps old names).
    for t in TABLES:
        op.execute(f"ALTER INDEX IF EXISTS ix_{t}_org_id RENAME TO ix_{t}_organization_id")
    predicate = (
        f"current_setting('{GUC}', true) = '{ADMIN}'"
        f" OR organization_id::text = current_setting('{GUC}', true)"
    )
    for t in TABLES:
        op.execute(
            f"ALTER TABLE {t} ALTER COLUMN organization_id SET DEFAULT "
            f"NULLIF(current_setting('{GUC}', true), '{ADMIN}')::uuid"
        )
        op.execute(f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {t} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {t} "
            f"USING ({predicate}) WITH CHECK ({predicate})"
        )


def downgrade() -> None:
    for t in TABLES:
        if _is_postgres():
            op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {t}")
            op.execute(f"ALTER TABLE {t} NO FORCE ROW LEVEL SECURITY")
            op.execute(f"ALTER TABLE {t} DISABLE ROW LEVEL SECURITY")
            op.execute(f"ALTER TABLE {t} ALTER COLUMN organization_id DROP DEFAULT")
        if _is_postgres():
            op.execute(f"ALTER INDEX IF EXISTS ix_{t}_organization_id RENAME TO ix_{t}_org_id")
        op.alter_column(t, "organization_id", new_column_name="org_id")

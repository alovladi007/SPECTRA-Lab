"""equipment + equipment_events + equipment_alarms tables

Revision ID: 20260516_0900_0013
Revises: 20260514_1100_0012
Create Date: 2026-05-16 09:00:00.000000

Backs the EquipmentManager that maintains HSMS connections to fab tools
and routes incoming S6F11 events + S5F1 alarms into typed DB tables.
All three tables are tenant-scoped under the same `tenant_isolation`
RLS policy as every other tenant-scoped table.

Tables
------

equipment
  Static config for each fab tool the platform talks to. One row per
  tool. The EquipmentManager polls this table at startup (and after
  config changes via `INSERT/UPDATE/DELETE`) to know what HSMS
  connections to open.

  id              UUID PK
  organization_id UUID FK organizations, NOT NULL — RLS-scoped
  name            VARCHAR — operator-facing slug ("stepper-1", "etch-bay-3")
                  Unique per org. The HTTP path /equipment/{name}/... uses it.
  kind            VARCHAR — vendor/model identifier ("asml-stepper-twinscan",
                  "amat-etch-centura", ...). Free-form for v1; future
                  iteration may FK this to a `equipment_kinds` lookup.
  hsms_host       VARCHAR — IP or hostname
  hsms_port       INTEGER — typically 5000
  hsms_session_id INTEGER — usually 0 or the tool's SDID
  hsms_role       VARCHAR — "active" (host initiates) or "passive" (tool initiates)
  enabled         BOOLEAN — set False to keep config but stop attempting connections
  description     TEXT, nullable — free-form notes
  created_at, updated_at  TIMESTAMPTZ

equipment_events
  One row per CEID firing received from a tool. Reports stored as JSONB
  so the schema doesn't change when reports are added. Indexed for the
  two most common queries: "recent events on this equipment" and
  "occurrences of this CEID across my org".

  id              UUID PK
  organization_id UUID FK organizations, NOT NULL — RLS-scoped
  equipment_id    UUID FK equipment ON DELETE CASCADE — which tool fired
  dataid          BIGINT — the tool's correlation id (U4 on the wire,
                  BIGINT in DB to be safe across schemas)
  ceid            BIGINT — collection event id
  reports         JSONB NOT NULL — array of {rptid, values} dicts
  occurred_at     TIMESTAMPTZ NOT NULL — host-side receive time; the wire
                  doesn't carry the tool's own timestamp on S6F11.

equipment_alarms
  One row per alarm event. We keep history: each fire creates a row;
  the matching clear updates `cleared_at`. "Currently active alarms"
  is `WHERE cleared_at IS NULL`.

  id              UUID PK
  organization_id UUID FK organizations, NOT NULL — RLS-scoped
  equipment_id    UUID FK equipment ON DELETE CASCADE
  alid            BIGINT — alarm id
  alcd            INTEGER — alarm code (severity bits 6-0; bit 7 is the
                  set/clear flag, but at the DB level we store the latest
                  observed alcd; the clear update zeroes bit 7)
  severity        INTEGER — convenience: bits 6-0 of alcd at fire time
  altx            TEXT — human-readable description
  fired_at        TIMESTAMPTZ NOT NULL
  cleared_at      TIMESTAMPTZ, nullable — set when matching clear arrives

Indexes
-------
- equipment(org_id) + (org_id, name) unique — for the RLS predicate +
  fast slug lookup
- equipment_events(org_id) + (equipment_id, occurred_at DESC) +
  (org_id, ceid, occurred_at DESC)
- equipment_alarms(org_id) + (equipment_id, alid, fired_at DESC) +
  (org_id) WHERE cleared_at IS NULL — partial index for "active alarms"

RLS
---
Same `tenant_isolation` policy as migrations 0009-0012.
"""

from alembic import op
import sqlalchemy as sa

revision = "20260516_0900_0013"
down_revision = "20260514_1100_0012"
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
    # equipment
    # ----------------------------------------------------------------------
    op.create_table(
        "equipment",
        sa.Column("id", _uuid_col(), primary_key=True),
        sa.Column(
            "organization_id",
            _uuid_col(),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("kind", sa.String(length=128), nullable=False),
        sa.Column("hsms_host", sa.String(length=256), nullable=False),
        sa.Column("hsms_port", sa.Integer, nullable=False),
        sa.Column("hsms_session_id", sa.Integer, nullable=False, server_default="0"),
        sa.Column(
            "hsms_role",
            sa.String(length=16),
            nullable=False,
            server_default="active",
        ),
        sa.Column(
            "enabled",
            sa.Boolean,
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column("description", sa.Text, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_equipment_organization_id", "equipment", ["organization_id"])
    op.create_index(
        "ix_equipment_org_name",
        "equipment",
        ["organization_id", "name"],
        unique=True,
    )
    _enable_rls("equipment")

    # ----------------------------------------------------------------------
    # equipment_events
    # ----------------------------------------------------------------------
    op.create_table(
        "equipment_events",
        sa.Column("id", _uuid_col(), primary_key=True),
        sa.Column(
            "organization_id",
            _uuid_col(),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "equipment_id",
            _uuid_col(),
            sa.ForeignKey("equipment.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("dataid", sa.BigInteger, nullable=False, server_default="0"),
        sa.Column("ceid", sa.BigInteger, nullable=False),
        sa.Column(
            "reports",
            _jsonb_col(),
            nullable=False,
            server_default="[]" if _is_postgres() else None,
        ),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_equipment_events_organization_id",
        "equipment_events",
        ["organization_id"],
    )
    op.create_index(
        "ix_equipment_events_eq_occurred",
        "equipment_events",
        ["equipment_id", sa.text("occurred_at DESC")],
    )
    op.create_index(
        "ix_equipment_events_org_ceid_occurred",
        "equipment_events",
        ["organization_id", "ceid", sa.text("occurred_at DESC")],
    )
    _enable_rls("equipment_events")

    # ----------------------------------------------------------------------
    # equipment_alarms
    # ----------------------------------------------------------------------
    op.create_table(
        "equipment_alarms",
        sa.Column("id", _uuid_col(), primary_key=True),
        sa.Column(
            "organization_id",
            _uuid_col(),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "equipment_id",
            _uuid_col(),
            sa.ForeignKey("equipment.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("alid", sa.BigInteger, nullable=False),
        sa.Column("alcd", sa.Integer, nullable=False),
        sa.Column("severity", sa.Integer, nullable=False, server_default="0"),
        sa.Column("altx", sa.Text, nullable=False, server_default=""),
        sa.Column(
            "fired_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("cleared_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_equipment_alarms_organization_id",
        "equipment_alarms",
        ["organization_id"],
    )
    op.create_index(
        "ix_equipment_alarms_eq_alid_fired",
        "equipment_alarms",
        ["equipment_id", "alid", sa.text("fired_at DESC")],
    )
    # Active-alarms partial index — Postgres-only optimization for
    # "give me all active alarms in my org".
    if _is_postgres():
        op.execute(
            "CREATE INDEX ix_equipment_alarms_active "
            "ON equipment_alarms (organization_id) "
            "WHERE cleared_at IS NULL"
        )
    _enable_rls("equipment_alarms")


def downgrade():
    _disable_rls("equipment_alarms")
    if _is_postgres():
        op.execute("DROP INDEX IF EXISTS ix_equipment_alarms_active")
    op.drop_index("ix_equipment_alarms_eq_alid_fired", table_name="equipment_alarms")
    op.drop_index("ix_equipment_alarms_organization_id", table_name="equipment_alarms")
    op.drop_table("equipment_alarms")

    _disable_rls("equipment_events")
    op.drop_index("ix_equipment_events_org_ceid_occurred", table_name="equipment_events")
    op.drop_index("ix_equipment_events_eq_occurred", table_name="equipment_events")
    op.drop_index("ix_equipment_events_organization_id", table_name="equipment_events")
    op.drop_table("equipment_events")

    _disable_rls("equipment")
    op.drop_index("ix_equipment_org_name", table_name="equipment")
    op.drop_index("ix_equipment_organization_id", table_name="equipment")
    op.drop_table("equipment")

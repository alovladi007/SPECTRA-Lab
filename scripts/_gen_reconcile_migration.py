"""One-shot generator: emit the Phase 1a schema-reconciliation migration.

Reads the shared ORM metadata (the source of truth) and the current
fresh-at-head DB schema, then emits an explicit, table-scoped Alembic
migration that makes the 22 drifted SHARED tables match the models
exactly (drop orphaned columns, add model columns with real types / FKs /
nullability). Only the named tables are touched — per-service tables
(cvd_*, equipment*, iv_sweeps, stdf_*) are never referenced, so there is
zero risk of dropping them (unlike a blanket autogenerate).

Run:  python scripts/_gen_reconcile_migration.py > alembic/versions/<file>.py
This script is a build tool, not shipped runtime code.
"""

import os

os.environ.setdefault("JWT_SECRET", "x")
os.environ.setdefault("ENVIRONMENT", "development")

import importlib

from sqlalchemy import create_engine
from sqlalchemy import inspect as sqla_inspect
from sqlalchemy.dialects import postgresql

from services.shared.db.base import Base
import services.shared.db.models  # noqa: F401  (register shared models)

# Pull in the analysis ORM models that also live on the shared Base so the
# metadata is complete for the tables we touch. (These import cleanly; the
# process_control ones don't matter here — none of their tables drift.)
for _m in [
    "services.analysis.app.models.cvd",
    "services.analysis.app.models.diffusion",
    "services.analysis.app.models.oxidation",
    "services.analysis.app.models.predictive_maintenance",
    "services.analysis.app.models.calibration",
    "services.analysis.app.models.stdf",
]:
    importlib.import_module(_m)

DB_URL = os.environ["DATABASE_URL"]
insp = sqla_inspect(create_engine(DB_URL))
db_tables = set(insp.get_table_names())


def col_type_src(col):
    """Return alembic source text for a column's type."""
    t = col.type
    # Custom TypeDecorators in the models compile to these on postgres.
    cls = t.__class__.__name__
    if cls in ("JSONBCompat",) or isinstance(t, postgresql.JSONB):
        return "postgresql.JSONB(astext_type=sa.Text())"
    if cls in ("UUIDCompat",) or isinstance(t, postgresql.UUID):
        return "postgresql.UUID(as_uuid=True)"
    if cls == "String":
        return f"sa.String(length={t.length})" if t.length else "sa.String()"
    if cls == "Text":
        return "sa.Text()"
    if cls == "Boolean":
        return "sa.Boolean()"
    if cls == "Integer":
        return "sa.Integer()"
    if cls == "BigInteger":
        return "sa.BigInteger()"
    if cls == "Float":
        return "sa.Float()"
    if cls == "Numeric":
        return f"sa.Numeric(precision={t.precision}, scale={t.scale})"
    if cls in ("DateTime", "TIMESTAMP"):
        tz = getattr(t, "timezone", False)
        return f"sa.DateTime(timezone={tz})"
    if cls == "Date":
        return "sa.Date()"
    if cls == "Enum":
        # The PG enum type already exists (created by an earlier migration).
        return f"postgresql.ENUM(name={t.name!r}, create_type=False)"
    return f"sa.{cls}()"


def server_default_for(col):
    """Synthesize a server_default for a NOT NULL column so the ADD succeeds
    on a populated table; we drop the default afterwards to stay faithful to
    the model (which declares no server_default). Returns (sql_text|None).
    FK columns get None — they can't have a synthetic default; their tables
    are empty at migration time."""
    if col.nullable:
        return None
    if col.foreign_keys:
        return None
    t = col.type.__class__.__name__
    if t in ("JSONBCompat",) or isinstance(col.type, postgresql.JSONB):
        return "'{}'::jsonb"
    if t in ("String", "Text"):
        return "''"
    if t == "Boolean":
        return "false"
    if t in ("Integer", "BigInteger", "Float", "Numeric"):
        return "0"
    if t in ("DateTime", "TIMESTAMP"):
        return "now()"
    if t == "Date":
        return "now()"
    return None


def fk_target(col):
    for fk in col.foreign_keys:
        return fk.target_fullname  # e.g. "users.id"
    return None


# Deterministic table order: parents before children isn't needed since we
# only add columns to existing tables, but keep it stable/alphabetical.
adds = {}  # table -> list[col]
drops = {}  # table -> list[colname]
for table in sorted(Base.metadata.tables):
    if table not in db_tables:
        continue
    tbl = Base.metadata.tables[table]
    model_cols = {c.name: c for c in tbl.columns}
    db_cols = {c["name"] for c in insp.get_columns(table)}
    add = [model_cols[n] for n in model_cols if n not in db_cols]
    drop = sorted(db_cols - set(model_cols))
    if add:
        adds[table] = sorted(add, key=lambda c: c.name)
    if drop:
        drops[table] = drop

touched = sorted(set(adds) | set(drops))

OUT = []
w = OUT.append
w('"""Phase 1a: reconcile shared-model tables with the ORM models')
w("")
w("Revision ID: 20260531_1200_0014")
w("Revises: 20260516_0900_0013")
w("Create Date: 2026-05-31 12:00:00.000000")
w("")
w("The shared ORM models in services/shared/db/models.py were redesigned")
w("(columns renamed/added/removed) but the migration chain never followed,")
w("so a fresh `alembic upgrade head` produced a schema missing 73 model")
w("columns and carrying 78 orphaned ones across 22 tables. Every ORM query")
w("on these tables (get_current_user's users SELECT, the LIMS routers, the")
w("demo seed) therefore failed. This migration makes the schema match the")
w("models exactly for those tables.")
w("")
w("Scope is EXPLICIT and table-named — only the drifted shared tables are")
w("touched. Per-service tables (cvd_*, equipment*, iv_sweeps, stdf_*) are")
w("never referenced. Pre-production: the redesigned columns carry no data")
w("worth preserving (drop/add renames), so orphaned columns are dropped")
w("CASCADE and new columns added fresh. NOT NULL columns get a temporary")
w("server_default so the ADD succeeds, then the default is dropped to match")
w("the model; NOT NULL FK columns are added directly (their tables are")
w("empty at migration time).")
w('"""')
w("")
w("from alembic import op")
w("import sqlalchemy as sa")
w("from sqlalchemy.dialects import postgresql")
w("")
w('revision = "20260531_1200_0014"')
w('down_revision = "20260516_0900_0013"')
w("branch_labels = None")
w("depends_on = None")
w("")
w("")
w("def upgrade() -> None:")
w("    bind = op.get_bind()")
w('    if bind.dialect.name != "postgresql":')
w("        # SQLite test fixtures build the schema via Base.metadata.create_all,")
w("        # which already matches the models — nothing to reconcile.")
w("        return")
w("")
for table in touched:
    w(f"    # ---- {table} ----")
    for colname in drops.get(table, []):
        w(f"    op.execute('ALTER TABLE {table} DROP COLUMN IF EXISTS " f'"{colname}" CASCADE\')')
    for col in adds.get(table, []):
        type_src = col_type_src(col)
        nullable = col.nullable
        sd = server_default_for(col)
        fk = fk_target(col)
        # JSONB columns with a model default get a permanent server_default '{}'.
        is_jsonb = (col.type.__class__.__name__ == "JSONBCompat") or isinstance(
            col.type, postgresql.JSONB
        )
        permanent_sd = "'{}'::jsonb" if (is_jsonb and col.nullable) else None
        parts = [f'"{col.name}"', type_src, f"nullable={nullable}"]
        if permanent_sd:
            parts.append(f'server_default=sa.text("{permanent_sd}")')
        elif sd:
            parts.append(f'server_default=sa.text("{sd}")')
        w(f"    op.add_column('{table}', sa.Column({', '.join(parts)}))")
        if sd and not permanent_sd:
            # Drop the temporary backfill default to match the model.
            w(f"    op.alter_column('{table}', '{col.name}', server_default=None)")
        if fk:
            tgt_table, tgt_col = fk.split(".")
            fkname = f"fk_{table}_{col.name}_{tgt_table}"
            w(
                f"    op.create_foreign_key('{fkname}', '{table}', "
                f"'{tgt_table}', ['{col.name}'], ['{tgt_col}'])"
            )
    w("")
w("")
w("def downgrade() -> None:")
w("    bind = op.get_bind()")
w('    if bind.dialect.name != "postgresql":')
w("        return")
w("    # Best-effort reverse: drop the columns we added. Orphaned columns are")
w("    # NOT restored (their data is gone and the model no longer defines them).")
for table in reversed(touched):
    for col in adds.get(table, []):
        w(f"    op.execute('ALTER TABLE {table} DROP COLUMN IF EXISTS " f'"{col.name}" CASCADE\')')
w("")

print("\n".join(OUT))

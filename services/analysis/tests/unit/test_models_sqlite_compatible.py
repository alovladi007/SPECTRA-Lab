"""The CVD + predictive-maintenance ORM models must be create_all-able on SQLite.

These models use postgres JSONB/UUID columns. Before the conftest @compiles
shims (JSONB→JSON, UUID→CHAR(36), ARRAY→JSON on the sqlite dialect) and the
duplicate-index fix in MaintenanceEvent, importing them and running
Base.metadata.create_all() against SQLite failed — so tests had to avoid the
real models entirely and use duck-typed stand-ins. This pins that they now
create cleanly, so future tests can use the real models.
"""

from __future__ import annotations

import sqlalchemy as sa

from services.shared.db.models import Base

# Importing these registers the real tables on the shared metadata.
from app.models import cvd as _cvd  # noqa: F401
from app.models import predictive_maintenance as _pdm  # noqa: F401


def test_cvd_and_pdm_tables_create_on_sqlite():
    wanted = {"cvd_recipes", "cvd_runs", "equipment_health", "maintenance_events"}
    tables = [t for t in Base.metadata.sorted_tables if t.name in wanted]
    assert wanted <= {t.name for t in tables}, "expected models not registered on metadata"

    engine = sa.create_engine("sqlite://")
    # Would raise "can't render element of type JSONB" (or "index already
    # exists") before the fixes.
    Base.metadata.create_all(engine, tables=tables)

    created = set(sa.inspect(engine).get_table_names())
    assert wanted <= created

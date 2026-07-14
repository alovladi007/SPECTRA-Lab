"""Unit tests: CMP parity endpoints (Phase 1.4).

GET /runs, GET /spc/configs and DELETE /spc/config/{id} did not exist —
the CMP MES page could only render a health panel. These tests cover the
new endpoints' contracts on a SQLite fixture: authenticated 200s with real
rows, honest empty lists, 404 on unknown config, 401 anonymous.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterator

os.environ.setdefault("DATABASE_URL", "sqlite://")

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _ANALYSIS_ROOT.parents[1]
for p in (str(_ANALYSIS_ROOT), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.modules.cmp import models as cmp_models  # noqa: E402
from app.modules.cmp.routers import router as cmp_router  # noqa: E402
from services.shared.db.deps import (  # noqa: E402
    get_current_user,
    get_db,
    get_tenant_db,
    require_engineer_or_above,
)
from services.shared.db.models import Base  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture()
def client() -> Iterator[TestClient]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)

    app = FastAPI()
    app.include_router(cmp_router)

    def _db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    # cmp routers moved to get_tenant_db in Phase 2.2a (RLS GUC sessions);
    # override BOTH deps onto the sqlite fixture engine.
    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_tenant_db] = _db
    app.dependency_overrides[get_current_user] = lambda: object()
    app.dependency_overrides[require_engineer_or_above] = lambda: object()
    with TestClient(app) as c:
        c._engine = engine  # type: ignore[attr-defined]
        c._factory = factory  # type: ignore[attr-defined]
        yield c
    Base.metadata.drop_all(bind=engine)


def _seed_run_and_config(factory) -> tuple[int, int]:
    db = factory()
    tool = cmp_models.CMPTool(
        name="POL-1", oem="X", model="Y", location="FAB1", tool_type=cmp_models.ToolType.POLISHER
    )
    db.add(tool)
    db.flush()
    platen = cmp_models.CMPPlaten(
        tool_id=tool.id,
        name="P1",
        diameter_mm=500.0,
        max_speed_rpm=150.0,
        platen_role=list(cmp_models.PlatenRole)[0],
    )
    head = cmp_models.CMPHead(
        tool_id=tool.id,
        name="H1",
        carrier_type=list(cmp_models.CarrierType)[0],
        wafer_diameter_mm=300.0,
    )
    db.add_all([platen, head])
    db.flush()
    run = cmp_models.CMPRun(
        tool_id=tool.id,
        platen_id=platen.id,
        head_id=head.id,
        lot_id="LOT-42",
        wafer_count=25,
        start_time=datetime(2026, 7, 1, 12, 0),
        status=cmp_models.RunStatus.COMPLETED,
        mean_removal_nm=310.5,
    )
    config = cmp_models.CMPSPCConfig(
        tool_id=tool.id,
        platen_id=platen.id,
        metric_name="removal_rate",
        layer_type=cmp_models.LayerType.ILD,
        target_value=300.0,
        ucl=330.0,
        lcl=270.0,
        window_size=50,
        is_active=True,
    )
    db.add_all([run, config])
    db.commit()
    ids = (run.id, config.id)
    db.close()
    return ids


def test_list_runs_returns_rows(client):
    run_id, _ = _seed_run_and_config(client._factory)
    resp = client.get("/api/cmp/runs")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 1
    assert body["runs"][0]["id"] == run_id
    assert body["runs"][0]["lot_id"] == "LOT-42"
    assert body["runs"][0]["mean_removal_nm"] == 310.5


def test_list_runs_honest_empty(client):
    resp = client.get("/api/cmp/runs")
    assert resp.status_code == 200
    assert resp.json() == {"runs": [], "total": 0, "limit": 50, "offset": 0}


def test_list_spc_configs_and_soft_delete(client):
    _, config_id = _seed_run_and_config(client._factory)

    listed = client.get("/api/cmp/spc/configs").json()
    assert [c["id"] for c in listed] == [config_id]

    assert client.delete(f"/api/cmp/spc/config/{config_id}").status_code == 204
    # Soft delete: gone from the active list, present with include_inactive.
    assert client.get("/api/cmp/spc/configs").json() == []
    inactive = client.get("/api/cmp/spc/configs?include_inactive=true").json()
    assert [c["id"] for c in inactive] == [config_id]


def test_delete_unknown_config_404(client):
    assert client.delete("/api/cmp/spc/config/9999").status_code == 404


def test_endpoints_require_auth():
    """Without dependency overrides the router-level auth gate applies."""
    app = FastAPI()
    app.include_router(cmp_router)
    with TestClient(app) as c:
        assert c.get("/api/cmp/runs").status_code == 401
        assert c.get("/api/cmp/spc/configs").status_code == 401
        assert c.delete("/api/cmp/spc/config/1").status_code == 401

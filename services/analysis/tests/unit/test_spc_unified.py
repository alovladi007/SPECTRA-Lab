"""Unified SPC query contracts using isolated SQLite and the actual mapped tables."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.routers import spc
from app.models.oxidation import OxidationType


@pytest.fixture
def workspace():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    for model in (
        spc.CVDSPCSeries,
        spc.CVDSPCPoint,
        spc.DiffusionSPCSeries,
        spc.DiffusionSPCPoint,
        spc.OxidationRecipe,
        spc.OxidationRun,
    ):
        model.__table__.create(engine)
    with Session(engine) as db:
        org = uuid4()
        app = FastAPI()
        app.include_router(spc.router)
        app.dependency_overrides[spc.get_tenant_db] = lambda: db
        app.dependency_overrides[spc.get_current_user] = lambda: SimpleNamespace(
            organization_id=org
        )
        with TestClient(app) as client:
            yield db, org, client
    engine.dispose()


def test_empty_series_and_organization_totals(workspace):
    db, org, client = workspace
    assert client.get("/dashboard").json()["total_series"] == 0
    for i in range(105):
        db.add(
            spc.DiffusionSPCSeries(
                org_id=org, name=f"Sample {i:03}", parameter="measurement", cpk=2.0
            )
        )
    foreign = spc.DiffusionSPCSeries(org_id=uuid4(), name="Foreign", parameter="other")
    db.add(foreign)
    db.commit()
    first = client.get("/series").json()
    second = client.get("/series?skip=100").json()
    assert len(first) == 100 and len(second) == 5
    assert len({s["id"] for s in first + second}) == 105
    assert first[0]["control_status"] == "NO_DATA"
    assert first[0]["chart_type"] is None
    assert first[0]["cpk"] is None
    assert client.get("/series?status=IN_CONTROL").json() == []
    summary = client.get("/dashboard").json()
    assert summary["no_data_count"] == summary["total_series"] == 105
    assert summary["in_control_count"] == summary["total_violations"] == 0
    assert summary["capability_summary"]["average_cpk"] is None
    assert summary["top_violating_parameters"] == []
    assert client.get(f"/series/{foreign.id}/points").status_code == 404
    assert client.get("/parameters").json()[0]["total_series"] == 105


@pytest.mark.parametrize("process", ["diffusion", "cvd"])
def test_dates_scope_counts_latest_flag_and_threshold(workspace, process):
    db, org, client = workspace
    series_class, point_class = (
        (spc.DiffusionSPCSeries, spc.DiffusionSPCPoint)
        if process == "diffusion"
        else (spc.CVDSPCSeries, spc.CVDSPCPoint)
    )
    row = series_class(org_id=org, name="Signal", parameter="width", cpk=1.5)
    db.add(row)
    db.flush()
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(5):
        db.add(
            point_class(
                series_id=row.id,
                org_id=org if i < 4 else uuid4(),
                value=i,
                ts=base + timedelta(days=i),
                violation=i != 1,
                violation_rules={"rules": ["Outside limits", None]} if i == 2 else None,
            )
        )
    db.commit()
    dashboard = client.get("/dashboard").json()
    assert dashboard["total_violations"] == 3
    assert dashboard["capability_summary"]["average_cpk"] == 1.5
    assert dashboard["recent_violations"][0]["violation_count"] == 3
    assert len(client.get("/series?status=OUT_OF_CONTROL").json()) == 1
    assert client.get("/series?status=IN_CONTROL").json() == []
    params = {
        "process_type": process,
        "start_date": "2026-01-02T00:00:00",
        "end_date": "2026-01-02T19:00:00-05:00",
    }
    results = client.get("/violations", params=params).json()
    assert len(results) == 1
    assert results[0]["violation_count"] == 1
    assert results[0]["control_status"] == "WARNING"
    assert results[0]["latest_violation_time"].startswith("2026-01-03T00:00")
    assert client.get("/violations", params={**params, "min_violations": 2}).json() == []
    assert client.get("/violations?start_date=2026-02-01T00:00:00Z").json() == []
    points_url = f"/series/{row.id}/points"
    assert [p["value"] for p in client.get(points_url, params=params).json()] == [2, 1]
    assert len(client.get(points_url).json()) == 4
    assert client.get(points_url, params=params).json()[0]["rule_violations"] == ["Outside limits"]
    for path in ["/violations", points_url]:
        assert (
            client.get(path, params={**params, "start_date": "2026-02-01T00:00:00Z"}).status_code
            == 422
        )


def test_oxidation_range_uses_flags_from_full_history(workspace):
    db, org, client = workspace
    furnace = uuid4()
    recipe = spc.OxidationRecipe(
        org_id=org,
        furnace_id=furnace,
        name="Example",
        oxidation_type=OxidationType.DRY,
        temperature_c=1,
        time_minutes=1,
    )
    db.add(recipe)
    db.flush()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(32):
        db.add(
            spc.OxidationRun(
                org_id=org,
                furnace_id=furnace,
                recipe_id=recipe.id,
                measured_thickness_nm=200 if i in (12, 31) else 100,
                completed_at=start + timedelta(hours=i),
            )
        )
    db.commit()
    assert client.get("/violations").json()[0]["violation_count"] == 2
    params = {"start_date": "2026-01-01T12:00:00Z", "end_date": "2026-01-01T12:00:00Z"}
    violation = client.get("/violations", params=params).json()[0]
    assert violation["violation_count"] == 1
    assert violation["latest_violation_time"].startswith("2026-01-01T12:00")
    points = client.get(f"/series/{recipe.id}/points", params=params).json()
    assert len(points) == 1 and points[0]["violates_rule"]
    assert client.get("/violations?end_date=2026-01-01T11:59:59Z").json() == []

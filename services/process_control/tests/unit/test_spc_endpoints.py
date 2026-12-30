"""SPC router contracts with an isolated SQLite session and no service startup."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, update
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from services.process_control.app.api import endpoints as spc
from services.shared.db.models import UserRole

pytestmark = pytest.mark.unit

BASE = "/api/v1/spc"
SERIES = {
    "name": "Film width",
    "path": "tests/spc/width",
    "metric": "width",
    "entity_type": "run",
}
LIMITS = {"ctrl_lcl": 0, "ctrl_ucl": 10, "spec_lcl": -1, "spec_ucl": 12}


@pytest.fixture
def monitor():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    for model in (spc.SPCSeries, spc.SPCPoint, spc.SPCAlert):
        model.__table__.create(engine)
    user = SimpleNamespace(
        id=uuid4(), organization_id=uuid4(), role=UserRole.ENGINEER, email="test@example.org"
    )
    with Session(engine) as db:
        # Migration 0014 removed the opened_at database default. A table
        # created from current ORM metadata would otherwise hide an omission.
        @event.listens_for(db, "before_flush")
        def check_opened_at(session, *_):
            for row in session.new:
                if isinstance(row, spc.SPCAlert):
                    assert row.opened_at is not None

        app = FastAPI()
        app.include_router(spc.spc_router)
        app.dependency_overrides[spc.get_db] = lambda: db
        app.dependency_overrides[spc.get_current_user] = lambda: user
        with TestClient(app) as client:
            yield client, db, user
    engine.dispose()


def create_series(client, **limits):
    result = client.post(f"{BASE}/series", json={**SERIES, **limits})
    assert result.status_code == 201, result.text
    return result.json()


def test_first_point_raises_alert_with_explicit_timestamp_and_scoped_ack(monitor):
    client, db, user = monitor
    series = create_series(client, **LIMITS)
    assert {k: series[k] for k in LIMITS} == LIMITS
    assert series["organization_id"] == str(user.organization_id)
    points = f"{BASE}/series/{series['id']}/points"
    result = client.post(points, json={"value": 11})
    assert result.status_code == 201, result.text
    point = result.json()["point"]
    assert point["ts"].endswith("Z")
    assert point["moving_range"] is None
    assert point["violations"] == {"rules": ["Rule 1"]}
    assert client.get(points).json() == [point]
    (alert,) = result.json()["new_alerts"]
    assert alert["point_id"] == point["id"]
    assert alert["opened_at"] == point["ts"]
    assert alert["severity"] == "critical"
    alerts = f"{BASE}/alerts?acknowledged=false&series_id={series['id']}"
    ack = f"{BASE}/alerts/{alert['id']}/acknowledge"
    assert client.get(alerts).json() == [alert]

    original_org = user.organization_id
    user.organization_id = uuid4()
    assert client.get(alerts).json() == []
    assert client.post(ack).status_code == 404
    assert client.post(points, json={"value": 9}).status_code == 404
    user.organization_id = original_org
    user.role = UserRole.VIEWER
    assert client.get(alerts).json() == [alert]
    assert client.post(ack).status_code == 403
    assert client.post(points, json={"value": 8}).status_code == 403
    assert client.post(f"{BASE}/series", json=SERIES).status_code == 403
    user.role = UserRole.ENGINEER
    saved = client.post(ack).json()
    assert saved["acknowledged"] and saved["acknowledged_at"]
    assert client.post(ack).json() == saved
    assert client.get(alerts).json() == []
    assert db.get(spc.SPCAlert, UUID(alert["id"])).acknowledged_by == user.id


def test_unchecked_and_checked_zero_are_distinct(monitor):
    client, _, _ = monitor
    for limits, expected in [({}, {}), ({"spec_ucl": 12}, {}), (LIMITS, {"rules": []})]:
        series = create_series(client, **limits)
        points = f"{BASE}/series/{series['id']}/points"
        result = client.post(points, json={"value": 0}).json()
        assert result["point"]["value"] == 0
        assert result["point"]["violations"] == expected
        assert result["new_alerts"] == []


@pytest.mark.parametrize(
    "limits",
    [
        {"ctrl_lcl": 0},
        {"ctrl_ucl": 1},
        {"ctrl_lcl": 2, "ctrl_ucl": 1},
        {"ctrl_lcl": 1, "ctrl_ucl": 1},
        {"ctrl_lcl": 0, "ctrl_ucl": "Infinity"},
        {"spec_lcl": "NaN"},
        {"spec_lcl": 5, "spec_ucl": 4},
    ],
)
def test_invalid_limits_are_rejected(monitor, limits):
    client, db, _ = monitor
    assert client.post(f"{BASE}/series", json={**SERIES, **limits}).status_code == 422
    assert db.query(spc.SPCSeries).count() == 0


def test_history_and_rule_window_use_the_same_tenant_and_tiebreaker(monitor):
    client, db, user = monitor
    series = create_series(client, **LIMITS)
    points = f"{BASE}/series/{series['id']}/points"
    ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for i, value in enumerate([1, 3, 9, 9]):
        db.add(
            spc.SPCPoint(
                id=UUID(int=i + 1),
                series_id=UUID(series["id"]),
                organization_id=user.organization_id if i < 2 else uuid4(),
                value=value,
                ts=ts + timedelta(minutes=max(0, i - 1)),
            )
        )
    db.commit()
    assert [p["value"] for p in client.get(points).json()] == [3, 1]
    result = client.post(points, json={"value": 5}).json()
    assert result["point"]["moving_range"] == 2
    # Two foreign readings above 2 sigma would otherwise trigger Rule 2.
    assert result["point"]["violations"] == {"rules": []}
    assert result["new_alerts"] == []


def test_history_handles_nullable_metadata_and_nonfinite_legacy_values(monitor):
    client, db, user = monitor
    series = create_series(client, **LIMITS)
    series_id = UUID(series["id"])
    points = f"{BASE}/series/{series_id}/points"
    for value in ["NaN", "Infinity", "-Infinity", None]:
        assert client.post(points, json={"value": value}).status_code == 422
    assert client.get(points).json() == []

    db.execute(
        update(spc.SPCSeries)
        .where(spc.SPCSeries.id == series_id)
        .values(chart_type=None, subgroup_size=None)
    )
    for i, value in enumerate([9, 9, float("inf")]):
        db.add(
            spc.SPCPoint(
                series_id=series_id,
                organization_id=user.organization_id,
                ts=datetime(2026, 1, 1, i, tzinfo=timezone.utc),
                value=value,
            )
        )
    db.commit()
    (legacy,) = client.get(f"{BASE}/series").json()
    assert legacy["chart_type"] is legacy["subgroup_size"] is None
    assert [p["value"] for p in client.get(points).json()] == [None, 9, 9]
    after_gap = client.post(points, json={"value": 6}).json()
    assert after_gap["point"]["moving_range"] is None
    assert after_gap["point"]["violations"] == {}
    # Restore the chart metadata and confirm a missing sample breaks the rule window.
    db.execute(
        update(spc.SPCSeries)
        .where(spc.SPCSeries.id == series_id)
        .values(chart_type="I-MR", subgroup_size=1)
    )
    db.commit()
    next_point = client.post(points, json={"value": 7}).json()
    assert next_point["point"]["moving_range"] == 1
    assert next_point["point"]["violations"] == {"rules": []}
    assert after_gap["new_alerts"] == []


@pytest.mark.parametrize(
    "timestamp",
    ["2026-01-01T14:00:00-05:00", "2026-01-02T01:30:00+06:30", "2026-01-01T19:00:00"],
)
def test_spc_history_is_always_utc(timestamp):
    point = spc.SPCPointResponse(id=uuid4(), series_id=uuid4(), ts=timestamp, value=0)
    assert point.model_dump(mode="json")["ts"] == "2026-01-01T19:00:00Z"


@pytest.mark.parametrize(
    "chart, size", [("Xbar-R", 2), ("EWMA", 1), ("CUSUM", 1), ("I-MR", 2), ("unknown", 1)]
)
def test_incompatible_limits_never_trigger_individual_checks(monitor, chart, size):
    client, db, _ = monitor
    options = {"chart_type": chart, "subgroup_size": size}
    response = client.post(f"{BASE}/series", json={**SERIES, **LIMITS, **options})
    assert response.status_code == 422
    assert db.query(spc.SPCSeries).count() == 0
    series = create_series(client, **options)
    # Historical chart with existing limits. Retain the observations for review.
    db.execute(update(spc.SPCSeries).where(spc.SPCSeries.id == UUID(series["id"])).values(**LIMITS))
    db.commit()
    path = f"{BASE}/series/{series['id']}/points"
    for value in (11, 1):
        result = client.post(path, json={"value": value, "subgroup": "A"}).json()
        assert result["new_alerts"] == []
        assert result["point"]["violations"] == {}
        assert result["point"]["moving_range"] is None
    assert [p["value"] for p in client.get(path).json()] == [1, 11]
    assert client.get(f"{BASE}/alerts").json() == []

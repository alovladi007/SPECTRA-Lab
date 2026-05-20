"""HTTP-level tests for the equipment router.

Strategy mirrors the existing STDF / instruments router tests: a
throwaway FastAPI app, an in-memory SQLite session, seeded rows.
The equipment, equipment_events, and equipment_alarms tables come
from PR #36's migration 0013; on SQLite the RLS portion of the
migration short-circuits and `Base.metadata.create_all` is enough.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.models.equipment import Equipment, EquipmentAlarm, EquipmentEvent  # noqa: E402
from app.routers.equipment import router as equipment_router  # noqa: E402

from services.shared.db.base import Base  # noqa: E402
from services.shared.db.deps import get_current_user, get_db  # noqa: E402
from services.shared.db.models import Organization, User, UserRole  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_session() -> Iterator[Session]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    sm = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    session = sm()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


def _seed_org_user(session: Session) -> User:
    org = Organization(name="Acme Fab", slug="acme")
    session.add(org)
    session.flush()
    user = User(
        organization_id=org.id,
        email="ops@example.test",
        name="Ops",
        role=UserRole.ENGINEER,
        password_hash="x",
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


def _seed_equipment(
    session: Session, user: User, name: str = "stepper-1", kind: str = "asml-stepper"
) -> Equipment:
    eq = Equipment(
        organization_id=user.organization_id,
        name=name,
        kind=kind,
        hsms_host="127.0.0.1",
        hsms_port=5000,
        hsms_session_id=0,
        hsms_role="active",
        enabled=True,
    )
    session.add(eq)
    session.commit()
    session.refresh(eq)
    return eq


@pytest.fixture()
def app_with_router() -> FastAPI:
    app = FastAPI()
    app.include_router(equipment_router)
    return app


@pytest.fixture()
def client(app_with_router: FastAPI, db_session: Session) -> Iterator[TestClient]:
    user = _seed_org_user(db_session)
    app_with_router.dependency_overrides[get_current_user] = lambda: user
    app_with_router.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app_with_router) as c:
        # Stash the user on the client so tests can access user.id /
        # organization_id without re-querying.
        c.user = user  # type: ignore[attr-defined]
        yield c


# ---------------------------------------------------------------------------
# GET /equipment
# ---------------------------------------------------------------------------


def test_list_equipment_empty(client: TestClient):
    response = client.get("/api/v1/equipment")
    assert response.status_code == 200
    assert response.json() == []


def test_list_equipment_returns_seeded_rows(client: TestClient, db_session: Session):
    user = client.user  # type: ignore[attr-defined]
    _seed_equipment(db_session, user, name="z-last", kind="amat-etch")
    _seed_equipment(db_session, user, name="a-first", kind="asml-stepper")

    response = client.get("/api/v1/equipment")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    # Sorted by name ascending.
    assert body[0]["name"] == "a-first"
    assert body[1]["name"] == "z-last"
    # Fields present.
    assert body[0]["kind"] == "asml-stepper"
    assert body[0]["enabled"] is True
    assert body[0]["hsms_host"] == "127.0.0.1"


# ---------------------------------------------------------------------------
# GET /equipment/{id}
# ---------------------------------------------------------------------------


def test_get_equipment_by_id(client: TestClient, db_session: Session):
    user = client.user  # type: ignore[attr-defined]
    eq = _seed_equipment(db_session, user, name="stepper-7")
    response = client.get(f"/api/v1/equipment/{eq.id}")
    assert response.status_code == 200
    assert response.json()["name"] == "stepper-7"


def test_get_equipment_404_on_unknown_id(client: TestClient):
    response = client.get(f"/api/v1/equipment/{uuid.uuid4()}")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_get_equipment_422_on_malformed_uuid(client: TestClient):
    response = client.get("/api/v1/equipment/not-a-uuid")
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /equipment/{id}/events
# ---------------------------------------------------------------------------


def _seed_event(session: Session, eq: Equipment, ceid: int, when: datetime) -> EquipmentEvent:
    ev = EquipmentEvent(
        organization_id=eq.organization_id,
        equipment_id=eq.id,
        dataid=42,
        ceid=ceid,
        reports=[{"rptid": 1, "values": [1.0, "hello"]}],
        occurred_at=when,
    )
    session.add(ev)
    session.commit()
    return ev


def test_list_events_returns_newest_first(client: TestClient, db_session: Session):
    user = client.user  # type: ignore[attr-defined]
    eq = _seed_equipment(db_session, user)
    base = datetime(2026, 5, 19, 12, 0, 0, tzinfo=timezone.utc)
    _seed_event(db_session, eq, ceid=1001, when=base)
    _seed_event(db_session, eq, ceid=1002, when=base + timedelta(seconds=10))
    _seed_event(db_session, eq, ceid=1003, when=base + timedelta(seconds=20))

    response = client.get(f"/api/v1/equipment/{eq.id}/events")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 3
    # Newest first.
    assert [e["ceid"] for e in body] == [1003, 1002, 1001]


def test_list_events_filter_since(client: TestClient, db_session: Session):
    user = client.user  # type: ignore[attr-defined]
    eq = _seed_equipment(db_session, user)
    base = datetime(2026, 5, 19, 12, 0, 0, tzinfo=timezone.utc)
    _seed_event(db_session, eq, ceid=1, when=base)
    _seed_event(db_session, eq, ceid=2, when=base + timedelta(hours=1))
    _seed_event(db_session, eq, ceid=3, when=base + timedelta(hours=2))

    # `since` filter — only events at or after the cutoff.
    response = client.get(
        f"/api/v1/equipment/{eq.id}/events",
        params={"since": "2026-05-19T12:30:00+00:00"},
    )
    assert response.status_code == 200
    ceids = [e["ceid"] for e in response.json()]
    assert ceids == [3, 2]  # base+2h, base+1h (newest first); base excluded


def test_list_events_404_on_unknown_equipment(client: TestClient):
    """The events query for a non-existent equipment_id must return 404
    (not just an empty list) so the UI can distinguish 'wrong id' from
    'no events yet'."""
    response = client.get(f"/api/v1/equipment/{uuid.uuid4()}/events")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /equipment/{id}/alarms — fire/clear filtering
# ---------------------------------------------------------------------------


def _seed_alarm(
    session: Session,
    eq: Equipment,
    alid: int,
    fired_at: datetime,
    cleared_at: datetime | None = None,
) -> EquipmentAlarm:
    al = EquipmentAlarm(
        organization_id=eq.organization_id,
        equipment_id=eq.id,
        alid=alid,
        alcd=0x84 if cleared_at is None else 0x04,
        severity=4,
        altx=f"alarm {alid}",
        fired_at=fired_at,
        cleared_at=cleared_at,
    )
    session.add(al)
    session.commit()
    return al


def test_list_alarms_active_only(client: TestClient, db_session: Session):
    user = client.user  # type: ignore[attr-defined]
    eq = _seed_equipment(db_session, user)
    base = datetime(2026, 5, 19, 10, 0, 0, tzinfo=timezone.utc)
    # 2 active + 1 cleared
    _seed_alarm(db_session, eq, alid=1, fired_at=base)
    _seed_alarm(db_session, eq, alid=2, fired_at=base + timedelta(hours=1))
    _seed_alarm(
        db_session,
        eq,
        alid=3,
        fired_at=base + timedelta(hours=2),
        cleared_at=base + timedelta(hours=3),
    )

    response = client.get(f"/api/v1/equipment/{eq.id}/alarms", params={"active": "true"})
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    assert all(a["is_active"] for a in body)


def test_list_alarms_cleared_only(client: TestClient, db_session: Session):
    user = client.user  # type: ignore[attr-defined]
    eq = _seed_equipment(db_session, user)
    base = datetime(2026, 5, 19, 10, 0, 0, tzinfo=timezone.utc)
    _seed_alarm(db_session, eq, alid=1, fired_at=base)
    _seed_alarm(
        db_session,
        eq,
        alid=2,
        fired_at=base + timedelta(hours=1),
        cleared_at=base + timedelta(hours=2),
    )

    response = client.get(f"/api/v1/equipment/{eq.id}/alarms", params={"active": "false"})
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["alid"] == 2


def test_list_alarms_all(client: TestClient, db_session: Session):
    """Omitting `active` returns both active and cleared."""
    user = client.user  # type: ignore[attr-defined]
    eq = _seed_equipment(db_session, user)
    base = datetime(2026, 5, 19, 10, 0, 0, tzinfo=timezone.utc)
    _seed_alarm(db_session, eq, alid=1, fired_at=base)
    _seed_alarm(
        db_session,
        eq,
        alid=2,
        fired_at=base + timedelta(hours=1),
        cleared_at=base + timedelta(hours=2),
    )
    response = client.get(f"/api/v1/equipment/{eq.id}/alarms")
    assert response.status_code == 200
    assert len(response.json()) == 2


# ---------------------------------------------------------------------------
# GET /equipment/active-alarms
# ---------------------------------------------------------------------------


def test_active_alarms_across_equipment(client: TestClient, db_session: Session):
    """The convenience endpoint pulls active alarms across ALL of the
    caller's equipment in one query. Useful for the fab-floor 'what's
    broken right now' view."""
    user = client.user  # type: ignore[attr-defined]
    eq1 = _seed_equipment(db_session, user, name="eq-1")
    eq2 = _seed_equipment(db_session, user, name="eq-2")
    base = datetime(2026, 5, 19, 10, 0, 0, tzinfo=timezone.utc)
    _seed_alarm(db_session, eq1, alid=1, fired_at=base)
    _seed_alarm(db_session, eq2, alid=2, fired_at=base + timedelta(hours=1))
    _seed_alarm(
        db_session,
        eq2,
        alid=3,
        fired_at=base + timedelta(hours=2),
        cleared_at=base + timedelta(hours=3),
    )

    response = client.get("/api/v1/equipment/active-alarms")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2  # eq1/alid-1 and eq2/alid-2; eq2/alid-3 is cleared
    assert all(a["is_active"] for a in body)
    # Newest first.
    assert body[0]["alid"] == 2  # base+1h
    assert body[1]["alid"] == 1  # base


def test_active_alarms_empty(client: TestClient):
    response = client.get("/api/v1/equipment/active-alarms")
    assert response.status_code == 200
    assert response.json() == []

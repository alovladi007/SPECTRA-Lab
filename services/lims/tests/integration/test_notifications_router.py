"""Notifications endpoint (Phase 6.2).

Functional coverage on the SQLite fixtures with get_tenant_db overridden to
the test session: listing/ordering, the unread count, user-addressing
(user_id NULL = org-wide, non-NULL = that user only), mark-read and
mark-all-read. Cross-ORG isolation is RLS's job (Postgres tenant tests) and
is deliberately not asserted here.
"""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from services.lims.app.main import app
from services.shared.db.deps import get_db, get_tenant_db
from services.shared.db.models import Notification

pytestmark = pytest.mark.integration


@pytest.fixture
def client(db_session):
    def _override():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = _override
    app.dependency_overrides[get_tenant_db] = _override
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _mk(db, org, *, title, user_id=None, read=False, age_minutes=0, type="run_completed"):
    n = Notification(
        organization_id=org.id,
        user_id=user_id,
        type=type,
        severity="info",
        title=title,
        read_at=datetime.utcnow() if read else None,
    )
    db.add(n)
    db.commit()
    if age_minutes:
        n.created_at = datetime.utcnow() - timedelta(minutes=age_minutes)
        db.commit()
    return n


def test_requires_auth(client):
    assert client.get("/api/notifications").status_code == 401


def test_list_orders_and_counts(client, db_session, org1, admin_user, admin_token, auth_header):
    _mk(db_session, org1, title="older", age_minutes=30)
    _mk(db_session, org1, title="newer")
    _mk(db_session, org1, title="already read", read=True, age_minutes=10)

    resp = client.get("/api/notifications", headers=auth_header(admin_token))
    assert resp.status_code == 200
    body = resp.json()
    titles = [n["title"] for n in body["notifications"]]
    assert titles == ["newer", "already read", "older"]
    assert body["unread_count"] == 2


def test_user_addressed_rows_hidden_from_others(
    client, db_session, org1, admin_user, engineer_user, admin_token, auth_header
):
    _mk(db_session, org1, title="org-wide")
    _mk(db_session, org1, title="for engineer only", user_id=engineer_user.id)

    body = client.get("/api/notifications", headers=auth_header(admin_token)).json()
    titles = [n["title"] for n in body["notifications"]]
    assert "org-wide" in titles
    assert "for engineer only" not in titles
    assert body["unread_count"] == 1


def test_mark_read_and_read_all(client, db_session, org1, admin_user, admin_token, auth_header):
    a = _mk(db_session, org1, title="a")
    _mk(db_session, org1, title="b")

    r = client.post(f"/api/notifications/{a.id}/read", headers=auth_header(admin_token))
    assert r.status_code == 200
    assert r.json()["read_at"] is not None

    body = client.get("/api/notifications", headers=auth_header(admin_token)).json()
    assert body["unread_count"] == 1

    r = client.post("/api/notifications/read-all", headers=auth_header(admin_token))
    assert r.json()["marked_read"] == 1
    body = client.get("/api/notifications", headers=auth_header(admin_token)).json()
    assert body["unread_count"] == 0


def test_mark_read_unknown_id_404s(client, admin_token, auth_header):
    # Must be a version-4 UUID: the route param is UUID4, and pydantic
    # rejects the all-zeros UUID with 422 before the handler runs.
    r = client.post(
        "/api/notifications/11111111-1111-4111-8111-111111111111/read",
        headers=auth_header(admin_token),
    )
    assert r.status_code == 404

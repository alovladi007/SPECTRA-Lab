"""Live directory checks for process-control HTTP requests and stream refreshes."""

from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from starlette.websockets import WebSocketDisconnect

from app.auth import get_current_user, get_optional_user
from app.routers import websocket as streams
from services.shared.db.deps import get_db
from services.shared.db.models import UserRole

pytestmark = pytest.mark.integration


@pytest.fixture
def directory(db_session):
    app = FastAPI()
    app.dependency_overrides[get_db] = lambda: db_session

    @app.get("/required")
    def required(request: Request, actor=Depends(get_current_user)):
        return dict(actor=request.state.user_id, role=actor.role, email=actor.email)

    @app.get("/optional")
    def optional(actor=Depends(get_optional_user)):
        return actor.user_id if actor else None

    return TestClient(app)


@pytest.mark.parametrize("kind", ["platform", "legacy"])
@pytest.mark.parametrize("change", ["inactive", "new_role", "moved"])
def test_current_authority(
    directory,
    db_session,
    engineer_user,
    pc_engineer_token,
    shared_engineer_token,
    org2,
    change,
    kind,
    pc_auth_header,
):
    token = pc_engineer_token if kind == "legacy" else shared_engineer_token
    headers = pc_auth_header(token)
    endpoint = "/required"
    actor = str(engineer_user.id)
    assert directory.get(endpoint, headers=headers).json()["actor"] == actor
    engineer_user.email = "new-address@example.invalid"
    db_session.commit()
    assert directory.get(endpoint, headers=headers).json()["email"] == engineer_user.email
    assert directory.get("/optional", headers=headers).json() == actor
    if change == "inactive":
        engineer_user.is_active = False
    elif change == "new_role":
        engineer_user.role = UserRole.VIEWER
    else:
        engineer_user.organization_id = org2.id
    db_session.commit()
    assert directory.get(endpoint, headers=headers).status_code == 401
    assert directory.get("/optional", headers=headers).json() is None


def test_role_mapping(directory, shared_pi_token, shared_technician_token, shared_auth_header):
    for token, expected in [(shared_pi_token, "engineer"), (shared_technician_token, "operator")]:
        response = directory.get("/required", headers=shared_auth_header(token))
        assert response.json()["role"] == expected
        refresh = shared_auth_header(token["refresh_token"])
        assert directory.get("/required", headers=refresh).status_code == 401


@pytest.mark.parametrize("kind", ["ion", "rtp"])
def test_stream_stops_on_account_deactivation(
    db_session, engineer_user, shared_engineer_token, monkeypatch, kind
):
    app = FastAPI()
    app.include_router(streams.router)
    factory = sessionmaker(bind=db_session.get_bind())
    monkeypatch.setattr(streams, "SessionLocal", factory)
    job = SimpleNamespace(
        org_id=str(engineer_user.organization_id),
        progress=0.2,
        current_step="read",
        status=streams.JobStatusEnum.RUNNING,
    )
    monkeypatch.setattr(streams.JobStore, "get_job_by_run_id", lambda key: job)
    token = shared_engineer_token["access_token"]
    with TestClient(app) as client:
        with client.websocket_connect(f"/api/{kind}/stream/fixture?token={token}") as ws:
            assert ws.receive_json()["type"] == "connected"
            assert ws.receive_json()["type"] == "progress"
            engineer_user.is_active = False
            db_session.commit()
            with pytest.raises(WebSocketDisconnect) as end:
                ws.receive_json()
            assert end.value.code == 1008
    assert "fixture" not in streams.manager.active_connections

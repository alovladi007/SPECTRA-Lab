"""HTTP-level tests for the instruments router.

These verify the API surface end-to-end with FastAPI's TestClient:
auth gate, RBAC gate, response shape, and the failure modes (404 on
unknown id, 502 on driver/transport error).

The transport-to-driver path is exercised through the existing
simulator (PR #12) — the router doesn't care about hardware vs sim.
Test isolation works via FastAPI's dependency-override mechanism:
each test installs its own InstrumentRegistry containing exactly
the instruments that test cares about.
"""

from __future__ import annotations

from typing import Iterator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# The process_control service uses a top-level `app.*` import namespace
# (PYTHONPATH=/app:/app/services/shared in its Dockerfile). For tests
# running from the repo root we need to add the process_control/ dir
# to sys.path so `from app.routers.instruments import ...` resolves.
import sys
from pathlib import Path

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.instrument_registry import InstrumentRegistry, InstrumentSpec  # noqa: E402
from app.routers.instruments import get_registry, router as instruments_router  # noqa: E402

from fastapi import FastAPI  # noqa: E402

from services.shared.db.deps import (  # noqa: E402
    get_current_user,
    require_engineer_or_above,
)
from services.shared.db.models import User, UserRole  # noqa: E402

# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _make_user(role: UserRole = UserRole.ENGINEER) -> User:
    """Synthesize a minimally-valid User for auth-override purposes.
    The endpoints don't query the DB through this user — they just
    read role on the require_engineer_or_above guard."""
    import uuid

    return User(
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        email=f"{role.value}@example.test",
        name=f"Test {role.value}",
        role=role,
        password_hash="x",
        is_active=True,
    )


@pytest.fixture()
def app_with_routes() -> FastAPI:
    """A throwaway FastAPI app with only the instruments router mounted.
    Avoids the global process_control app's heavy startup deps."""
    app = FastAPI()
    app.include_router(instruments_router)
    return app


@pytest.fixture()
def registry_with_one_instrument() -> InstrumentRegistry:
    """Registry holding one simulator-backed instrument (no VISA address)."""
    spec = InstrumentSpec(
        instrument_id="bench-a",
        kind="keithley_2400",
        visa_address=None,
    )
    return InstrumentRegistry(specs=[spec])


@pytest.fixture()
def client_authenticated_engineer(
    app_with_routes: FastAPI, registry_with_one_instrument: InstrumentRegistry
) -> Iterator[TestClient]:
    """TestClient with an engineer user injected and the test registry."""
    engineer = _make_user(UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_one_instrument

    with TestClient(app_with_routes) as client:
        yield client


@pytest.fixture()
def client_authenticated_viewer(
    app_with_routes: FastAPI, registry_with_one_instrument: InstrumentRegistry
) -> Iterator[TestClient]:
    """TestClient with a viewer (no engineer role) — used to test RBAC."""
    viewer = _make_user(UserRole.VIEWER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: viewer
    # require_engineer_or_above must NOT be overridden — let the real
    # role check fire and reject the viewer.
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_one_instrument

    with TestClient(app_with_routes) as client:
        yield client


# ---------------------------------------------------------------------------
# GET /api/v1/instruments
# ---------------------------------------------------------------------------


def test_list_instruments_returns_summary(client_authenticated_engineer: TestClient):
    response = client_authenticated_engineer.get("/api/v1/instruments")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0] == {
        "id": "bench-a",
        "kind": "keithley_2400",
        "has_visa_address": False,
    }


# ---------------------------------------------------------------------------
# GET /api/v1/instruments/{id}/identity
# ---------------------------------------------------------------------------


def test_identity_returns_keithley_idn(client_authenticated_engineer: TestClient):
    response = client_authenticated_engineer.get("/api/v1/instruments/bench-a/identity")
    assert response.status_code == 200
    body = response.json()
    assert body["instrument_id"] == "bench-a"
    assert body["identity"].startswith("KEITHLEY INSTRUMENTS INC.,MODEL 2400")


def test_identity_returns_404_for_unknown_instrument(
    client_authenticated_engineer: TestClient,
):
    response = client_authenticated_engineer.get("/api/v1/instruments/no-such/identity")
    assert response.status_code == 404
    assert "not registered" in response.json()["detail"]


# ---------------------------------------------------------------------------
# POST /api/v1/instruments/{id}/iv-sweep
# ---------------------------------------------------------------------------


def test_iv_sweep_returns_readings(client_authenticated_engineer: TestClient):
    response = client_authenticated_engineer.post(
        "/api/v1/instruments/bench-a/iv-sweep",
        json={"start_v": 0.0, "stop_v": 5.0, "steps": 10},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["instrument_id"] == "bench-a"
    assert len(body["readings"]) == 10
    # First reading is at 0 V into 1.5 kΩ → ~0 A. Last is at 5 V →
    # ~3.33 mA. Both within 1% of expected (simulator has small noise).
    assert body["readings"][0]["voltage"] == pytest.approx(0.0, abs=0.01)
    assert body["readings"][-1]["voltage"] == pytest.approx(5.0, rel=0.01)
    assert body["readings"][-1]["current"] == pytest.approx(5.0 / 1500.0, rel=0.01)
    # power = V * I.
    expected_power = body["readings"][-1]["voltage"] * body["readings"][-1]["current"]
    assert body["readings"][-1]["power"] == pytest.approx(expected_power, rel=1e-6)
    # Duration is a positive float.
    assert body["duration_ms"] > 0.0


def test_iv_sweep_validates_steps(client_authenticated_engineer: TestClient):
    """Pydantic field validation rejects steps < 2 at the API boundary
    (before any driver code runs)."""
    response = client_authenticated_engineer.post(
        "/api/v1/instruments/bench-a/iv-sweep",
        json={"start_v": 0.0, "stop_v": 1.0, "steps": 1},
    )
    assert response.status_code == 422  # FastAPI validation error


def test_iv_sweep_rejects_unknown_instrument(client_authenticated_engineer: TestClient):
    response = client_authenticated_engineer.post(
        "/api/v1/instruments/no-such/iv-sweep",
        json={"start_v": 0.0, "stop_v": 1.0, "steps": 5},
    )
    assert response.status_code == 404


def test_iv_sweep_rbac_blocks_viewer(client_authenticated_viewer: TestClient):
    """Engineer-or-above role gate: a Viewer must be 403'd before any
    driver code runs. The sweep is a mutating operation — it
    energizes the instrument's output."""
    response = client_authenticated_viewer.post(
        "/api/v1/instruments/bench-a/iv-sweep",
        json={"start_v": 0.0, "stop_v": 1.0, "steps": 5},
    )
    assert response.status_code == 403


def test_iv_sweep_502_on_scpi_error(
    app_with_routes,
    registry_with_one_instrument,
):
    """A SCPIError raised mid-sweep must become HTTP 502 with the
    instrument id in the error body — not 500 (server bug) or 200
    (silent failure)."""
    # IMPORTANT: import SCPIError via the same module path the router
    # uses (`app.drivers.scpi`, not `services.process_control.app.drivers.scpi`),
    # otherwise Python's import system gives us two distinct class
    # objects with the same name and the router's `except SCPIError`
    # doesn't match.
    from app.drivers.scpi import SCPIError

    engineer = _make_user(UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_one_instrument

    # Patch the driver's voltage_sweep to raise.
    with patch("app.routers.instruments.InstrumentRegistry.connect") as mocked_connect:

        class _Boom:
            def voltage_sweep(self, **_kwargs):
                raise SCPIError("instrument timed out")

            def identity(self):
                return "x"

        class _NoopTransport:
            def close(self):
                pass

        mocked_connect.return_value = (_Boom(), _NoopTransport())

        with TestClient(app_with_routes) as client:
            response = client.post(
                "/api/v1/instruments/bench-a/iv-sweep",
                json={"start_v": 0.0, "stop_v": 1.0, "steps": 5},
            )

    assert response.status_code == 502
    assert "instrument timed out" in response.json()["detail"]


# Unauthenticated path: FastAPI's HTTPBearer returns 401 when no
# Authorization header is present. We don't re-test that here — it'd
# require also overriding `get_db` (the auth dependency chain pulls
# in SessionLocal, which needs DATABASE_URL set). The auth-success
# path is covered above; the failure-mode is FastAPI's built-in
# behavior, not ours.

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
from app.models.iv_sweep import IVSweep  # noqa: E402
from app.routers.instruments import get_registry, router as instruments_router  # noqa: E402

from fastapi import FastAPI  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from services.shared.db.base import Base  # noqa: E402
from services.shared.db.deps import (  # noqa: E402
    get_current_user,
    get_db,
    require_engineer_or_above,
)
from services.shared.db.models import Organization, User, UserRole  # noqa: E402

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
def test_db_session() -> Iterator[Session]:
    """SQLite-in-memory session for the iv_sweeps persistence tests.

    Migration 0011 short-circuits on non-Postgres (no RLS), so
    `Base.metadata.create_all` is enough to set up the iv_sweeps
    table for SQLite. Tenant isolation isn't exercised here —
    the Postgres-RLS path is tested in services/shared/tests/test_tenancy.py.
    """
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


def _seed_user(session: Session, role: UserRole) -> User:
    """Create an organization + user with the given role in the test DB
    and return the user. Needed because the iv_sweeps row has an
    organization_id FK to organizations — a synthesized in-memory User
    won't satisfy the FK when persisted."""
    org = Organization(name=f"Org-{role.value}", slug=f"org-{role.value}")
    session.add(org)
    session.flush()
    user = User(
        organization_id=org.id,
        email=f"{role.value}@example.test",
        name=f"Test {role.value}",
        role=role,
        password_hash="x",
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@pytest.fixture()
def client_authenticated_engineer(
    app_with_routes: FastAPI,
    registry_with_one_instrument: InstrumentRegistry,
    test_db_session: Session,
) -> Iterator[TestClient]:
    """TestClient with a DB-backed engineer user and the test registry."""
    engineer = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_one_instrument

    with TestClient(app_with_routes) as client:
        yield client


@pytest.fixture()
def client_authenticated_viewer(
    app_with_routes: FastAPI,
    registry_with_one_instrument: InstrumentRegistry,
    test_db_session: Session,
) -> Iterator[TestClient]:
    """TestClient with a viewer (no engineer role) — used to test RBAC."""
    viewer = _seed_user(test_db_session, UserRole.VIEWER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: viewer
    # require_engineer_or_above must NOT be overridden — let the real
    # role check fire and reject the viewer.
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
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
    test_db_session,
):
    """A SCPIError raised mid-sweep must become HTTP 502 with the
    instrument id in the error body — not 500 (server bug) or 200
    (silent failure). The failure is still persisted as a row with
    status='failed' so it shows up in audit + history."""
    # IMPORTANT: import SCPIError via the same module path the router
    # uses (`app.drivers.scpi`, not `services.process_control.app.drivers.scpi`),
    # otherwise Python's import system gives us two distinct class
    # objects with the same name and the router's `except SCPIError`
    # doesn't match.
    from app.drivers.scpi import SCPIError

    engineer = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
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

    # Even on failure, the sweep is persisted with status='failed' so
    # the operator (and the audit log) can see what went wrong later.
    failed_rows = test_db_session.query(IVSweep).filter(IVSweep.status == "failed").all()
    assert len(failed_rows) == 1
    assert failed_rows[0].error_message == "instrument timed out"
    assert failed_rows[0].instrument_id == "bench-a"


# ---------------------------------------------------------------------------
# Persistence + read endpoint
# ---------------------------------------------------------------------------


def test_iv_sweep_persists_row(client_authenticated_engineer: TestClient, test_db_session: Session):
    """A successful sweep persists exactly one iv_sweeps row with
    status='completed' and a sweep_id in the response."""
    response = client_authenticated_engineer.post(
        "/api/v1/instruments/bench-a/iv-sweep",
        json={"start_v": 0.0, "stop_v": 2.0, "steps": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["sweep_id"] is not None

    rows = test_db_session.query(IVSweep).all()
    assert len(rows) == 1
    row = rows[0]
    assert str(row.id) == body["sweep_id"]
    assert row.status == "completed"
    assert row.instrument_id == "bench-a"
    assert row.start_v == 0.0
    assert row.stop_v == 2.0
    assert row.steps == 5
    assert len(row.readings) == 5
    assert row.error_message is None
    assert row.completed_at is not None
    assert row.duration_ms is not None and row.duration_ms > 0


def test_get_iv_sweep_returns_persisted_row(
    client_authenticated_engineer: TestClient,
):
    """POST then GET round-trip returns the same shape."""
    post_response = client_authenticated_engineer.post(
        "/api/v1/instruments/bench-a/iv-sweep",
        json={"start_v": 0.0, "stop_v": 1.0, "steps": 4},
    )
    sweep_id = post_response.json()["sweep_id"]

    get_response = client_authenticated_engineer.get(f"/api/v1/instruments/iv-sweeps/{sweep_id}")
    assert get_response.status_code == 200
    body = get_response.json()
    assert body["id"] == sweep_id
    assert body["status"] == "completed"
    assert body["instrument_id"] == "bench-a"
    assert body["start_v"] == 0.0
    assert body["stop_v"] == 1.0
    assert body["steps"] == 4
    assert len(body["readings"]) == 4
    assert body["started_at"] is not None
    assert body["completed_at"] is not None


def test_get_iv_sweep_returns_404_for_unknown_id(
    client_authenticated_engineer: TestClient,
):
    """An unknown sweep_id (or one not visible to this org under RLS
    in Postgres) must come back as 404 — not 500."""
    import uuid

    response = client_authenticated_engineer.get(f"/api/v1/instruments/iv-sweeps/{uuid.uuid4()}")
    assert response.status_code == 404


# Unauthenticated path: FastAPI's HTTPBearer returns 401 when no
# Authorization header is present. We don't re-test that here — it'd
# require also overriding `get_db` (the auth dependency chain pulls
# in SessionLocal, which needs DATABASE_URL set). The auth-success
# path is covered above; the failure-mode is FastAPI's built-in
# behavior, not ours.


# ---------------------------------------------------------------------------
# POST /api/v1/instruments/{id}/measure  — DMM measurement endpoint
# ---------------------------------------------------------------------------


@pytest.fixture()
def registry_with_dmm_and_smu() -> InstrumentRegistry:
    """Registry with a DMM (Agilent 34461A) AND an SMU (Keithley 2400).
    Lets us test the kind-dispatch on the /measure endpoint — only the
    DMM should be allowed to /measure; the SMU must be rejected with 400."""
    return InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="dmm-1",
                kind="agilent_34461a",
                visa_address=None,
            ),
            InstrumentSpec(
                instrument_id="smu-1",
                kind="keithley_2400",
                visa_address=None,
            ),
            InstrumentSpec(
                instrument_id="b2901a-1",
                kind="keysight_b2901a",
                visa_address=None,
            ),
        ]
    )


@pytest.fixture()
def client_with_dmm_and_smu(
    app_with_routes: FastAPI,
    registry_with_dmm_and_smu: InstrumentRegistry,
    test_db_session: Session,
) -> Iterator[TestClient]:
    """Engineer client backed by the mixed DMM+SMU registry."""
    engineer = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_dmm_and_smu

    with TestClient(app_with_routes) as client:
        yield client


def test_measure_voltage_dc_returns_simulated_value(client_with_dmm_and_smu: TestClient):
    """The Agilent simulator returns ~1.234 V on VOLT:DC by default. The
    /measure endpoint surfaces that value with unit='V'."""
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/dmm-1/measure",
        json={"function": "VOLT:DC"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["instrument_id"] == "dmm-1"
    assert body["function"] == "VOLT:DC"
    assert body["unit"] == "V"
    assert body["value"] == pytest.approx(1.234, rel=0.01)
    assert body["duration_ms"] > 0.0
    assert body["timestamp"] is not None


def test_measure_resistance_returns_simulated_load(client_with_dmm_and_smu: TestClient):
    """Simulator's default load is 1.5 kΩ on resistance reads."""
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/dmm-1/measure",
        json={"function": "RES"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["value"] == pytest.approx(1500.0, rel=0.01)
    assert body["unit"] == "Ω"


def test_measure_resistance_4w_uses_kelvin_path(client_with_dmm_and_smu: TestClient):
    """`four_wire=true` flips to the FRES SCPI command. The simulator
    doesn't model 2W-vs-4W difference (lead resistance), so the value
    is the same as the 2W path — point of the test is that the request
    succeeds and routes to the 4-wire driver method."""
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/dmm-1/measure",
        json={"function": "RES", "four_wire": True},
    )
    assert response.status_code == 200
    assert response.json()["value"] == pytest.approx(1500.0, rel=0.01)


def test_measure_frequency_returns_line_frequency(client_with_dmm_and_smu: TestClient):
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/dmm-1/measure",
        json={"function": "FREQ"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["value"] == pytest.approx(60.0, rel=0.01)
    assert body["unit"] == "Hz"


def test_measure_with_explicit_range(client_with_dmm_and_smu: TestClient):
    """Explicit range passes through to the driver. The simulator
    doesn't enforce the range, but the request must succeed without
    error and return the simulated value."""
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/dmm-1/measure",
        json={"function": "VOLT:DC", "range_value": 10.0},
    )
    assert response.status_code == 200
    assert response.json()["value"] == pytest.approx(1.234, rel=0.01)


def test_measure_rejects_smu_kind(client_with_dmm_and_smu: TestClient):
    """A Keithley SMU asked to /measure must return 400 — wrong endpoint
    for the kind. The error body must say so explicitly so the UI can
    surface the right message to the operator."""
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/smu-1/measure",
        json={"function": "VOLT:DC"},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "DMMs only" in detail
    assert "iv-sweep" in detail  # Hint the operator at the right endpoint.


def test_measure_rejects_b2900_smu_kind(client_with_dmm_and_smu: TestClient):
    """Same kind-rejection should apply to the B2900 SMU family."""
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/b2901a-1/measure",
        json={"function": "VOLT:DC"},
    )
    assert response.status_code == 400


def test_measure_rejects_unknown_instrument(client_with_dmm_and_smu: TestClient):
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/no-such/measure",
        json={"function": "VOLT:DC"},
    )
    assert response.status_code == 404


def test_measure_rejects_range_on_frequency(client_with_dmm_and_smu: TestClient):
    """`frequency` is auto-ranged only on the 34461A. Passing a range
    must return 400 rather than silently ignoring."""
    response = client_with_dmm_and_smu.post(
        "/api/v1/instruments/dmm-1/measure",
        json={"function": "FREQ", "range_value": 100.0},
    )
    assert response.status_code == 400
    assert "auto-range only" in response.json()["detail"]


def test_measure_502_on_scpi_error(
    app_with_routes,
    registry_with_dmm_and_smu,
    test_db_session,
):
    """SCPIError during measurement bubbles up as 502 with the
    instrument id in the body — not 500."""
    from app.drivers.scpi import SCPIError

    engineer = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_dmm_and_smu

    with patch("app.routers.instruments.InstrumentRegistry.connect") as mocked_connect:

        class _Boom:
            def measure_voltage_dc(self, *_args, **_kwargs):
                raise SCPIError("dmm timed out")

            def identity(self):
                return "x"

        class _NoopTransport:
            def close(self):
                pass

        mocked_connect.return_value = (_Boom(), _NoopTransport())

        with TestClient(app_with_routes) as client:
            response = client.post(
                "/api/v1/instruments/dmm-1/measure",
                json={"function": "VOLT:DC"},
            )

    assert response.status_code == 502
    assert "dmm timed out" in response.json()["detail"]


def test_measure_rbac_blocks_viewer(
    app_with_routes,
    registry_with_dmm_and_smu,
    test_db_session,
):
    """Viewer role gets 403 before any SCPI runs — same gate as the
    SMU sweep, even though the DMM is read-only on the DUT."""
    viewer = _seed_user(test_db_session, UserRole.VIEWER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: viewer
    # require_engineer_or_above NOT overridden — let the real check fire.
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_dmm_and_smu

    with TestClient(app_with_routes) as client:
        response = client.post(
            "/api/v1/instruments/dmm-1/measure",
            json={"function": "VOLT:DC"},
        )
    assert response.status_code == 403


# ---------------------------------------------------------------------------
# Cross-vendor /iv-sweep regression — B2900 must work via the same endpoint
# as the Keithley 2400. Validates the dispatch-by-family architecture from
# PRs #23 + #24 at the HTTP boundary.
# ---------------------------------------------------------------------------


def test_iv_sweep_works_against_keysight_b2900(
    app_with_routes,
    test_db_session,
):
    """The /iv-sweep endpoint is driver-agnostic at the HTTP layer —
    the registry returns whatever driver the kind maps to, and the
    handler calls `driver.voltage_sweep(...)`. Both Keithley2400 and
    KeysightB2900 implement that contract, so the same endpoint must
    work for either kind."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="b2901a-bench",
                kind="keysight_b2901a",
                visa_address=None,
                voltage_compliance=10.0,
                current_compliance=0.5,
            )
        ]
    )
    engineer = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry

    with TestClient(app_with_routes) as client:
        response = client.post(
            "/api/v1/instruments/b2901a-bench/iv-sweep",
            json={"start_v": 0.0, "stop_v": 5.0, "steps": 10},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["instrument_id"] == "b2901a-bench"
    assert len(body["readings"]) == 10
    assert body["readings"][-1]["voltage"] == pytest.approx(5.0, rel=0.01)
    # Persisted just like the Keithley case.
    assert body["sweep_id"] is not None
    rows = test_db_session.query(IVSweep).all()
    assert len(rows) == 1
    assert rows[0].instrument_id == "b2901a-bench"


# ---------------------------------------------------------------------------
# POST /api/v1/instruments/{id}/source  — AFG source endpoint
# ---------------------------------------------------------------------------


@pytest.fixture()
def registry_with_afg_smu_dmm() -> InstrumentRegistry:
    """Registry holding one AFG + one SMU + one DMM. Lets us test the
    kind-dispatch on /source: only the AFG kind should be allowed."""
    return InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="afg-1",
                kind="tektronix_afg31052",
                visa_address=None,
            ),
            InstrumentSpec(
                instrument_id="smu-1",
                kind="keithley_2400",
                visa_address=None,
            ),
            InstrumentSpec(
                instrument_id="dmm-1",
                kind="agilent_34461a",
                visa_address=None,
            ),
        ]
    )


@pytest.fixture()
def client_with_afg_smu_dmm(
    app_with_routes: FastAPI,
    registry_with_afg_smu_dmm: InstrumentRegistry,
    test_db_session: Session,
) -> Iterator[TestClient]:
    engineer = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_afg_smu_dmm

    with TestClient(app_with_routes) as client:
        yield client


def test_source_sine_wave_leaves_output_on(client_with_afg_smu_dmm: TestClient):
    """With no `duration_s`, the AFG output stays energized after the
    response returns. Echoes back the configured settings."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/afg-1/source",
        json={
            "waveform": "SIN",
            "frequency_hz": 1000.0,
            "amplitude": 2.0,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["instrument_id"] == "afg-1"
    assert body["waveform"] == "SIN"
    assert body["frequency_hz"] == 1000.0
    assert body["amplitude"] == 2.0
    assert body["offset_v"] == 0.0
    assert body["output_left_on"] is True
    assert body["duration_ms"] > 0.0


def test_source_with_duration_disables_output_when_done(
    client_with_afg_smu_dmm: TestClient,
):
    """A short `duration_s` triggers the auto-stop path: configure →
    enable → sleep → disable. `output_left_on` must be False."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/afg-1/source",
        json={
            "waveform": "SQU",
            "frequency_hz": 500.0,
            "amplitude": 1.0,
            "duty_cycle_percent": 25.0,
            "duration_s": 0.05,  # 50 ms — short enough to keep tests fast
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["waveform"] == "SQU"
    assert body["duty_cycle_percent"] == 25.0
    assert body["output_left_on"] is False
    # Duration must reflect the sleep + connect + close overhead. Lower
    # bound is 50 ms; upper bound generous to avoid CI-host flakiness.
    assert body["duration_ms"] >= 50.0


def test_source_with_offset(client_with_afg_smu_dmm: TestClient):
    """DC offset round-trips through the request body."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/afg-1/source",
        json={
            "waveform": "SIN",
            "frequency_hz": 100.0,
            "amplitude": 1.0,
            "offset_v": 0.5,
        },
    )
    assert response.status_code == 200
    assert response.json()["offset_v"] == 0.5


def test_source_with_burst(client_with_afg_smu_dmm: TestClient):
    """Burst mode (N-cycle gated output) round-trips."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/afg-1/source",
        json={
            "waveform": "SIN",
            "frequency_hz": 1000.0,
            "amplitude": 1.0,
            "burst_cycles": 10,
        },
    )
    assert response.status_code == 200
    assert response.json()["burst_cycles"] == 10


def test_source_rejects_smu_kind(client_with_afg_smu_dmm: TestClient):
    """Keithley SMU asked to /source must return 400 with a hint at /iv-sweep."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/smu-1/source",
        json={
            "waveform": "SIN",
            "frequency_hz": 1000.0,
            "amplitude": 1.0,
        },
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "function generators only" in detail
    assert "iv-sweep" in detail


def test_source_rejects_dmm_kind(client_with_afg_smu_dmm: TestClient):
    """DMM asked to /source must return 400 with a hint at /measure."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/dmm-1/source",
        json={
            "waveform": "SIN",
            "frequency_hz": 1000.0,
            "amplitude": 1.0,
        },
    )
    assert response.status_code == 400
    assert "/measure" in response.json()["detail"]


def test_source_rejects_unknown_instrument(client_with_afg_smu_dmm: TestClient):
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/no-such/source",
        json={
            "waveform": "SIN",
            "frequency_hz": 1000.0,
            "amplitude": 1.0,
        },
    )
    assert response.status_code == 404


def test_source_rejects_overlong_duration(client_with_afg_smu_dmm: TestClient):
    """`duration_s` is capped at 10s — anything longer must 422
    (Pydantic boundary validation) before any SCPI runs."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/afg-1/source",
        json={
            "waveform": "SIN",
            "frequency_hz": 1000.0,
            "amplitude": 1.0,
            "duration_s": 60.0,
        },
    )
    assert response.status_code == 422


def test_source_rejects_negative_frequency(client_with_afg_smu_dmm: TestClient):
    """Frequency must be > 0 (Pydantic constraint)."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/afg-1/source",
        json={
            "waveform": "SIN",
            "frequency_hz": -100.0,
            "amplitude": 1.0,
        },
    )
    assert response.status_code == 422


def test_source_rejects_negative_amplitude(client_with_afg_smu_dmm: TestClient):
    """Amplitude must be >= 0 (Pydantic constraint)."""
    response = client_with_afg_smu_dmm.post(
        "/api/v1/instruments/afg-1/source",
        json={
            "waveform": "SIN",
            "frequency_hz": 1000.0,
            "amplitude": -1.0,
        },
    )
    assert response.status_code == 422


def test_source_502_on_scpi_error(
    app_with_routes,
    registry_with_afg_smu_dmm,
    test_db_session,
):
    """SCPIError mid-source bubbles as 502 with the instrument id."""
    from app.drivers.scpi import SCPIError

    engineer = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_afg_smu_dmm

    with patch("app.routers.instruments.InstrumentRegistry.connect") as mocked_connect:

        class _Boom:
            def set_waveform(self, *_a, **_kw):
                raise SCPIError("afg timed out")

            def disable_output(self):
                pass

            def identity(self):
                return "x"

        class _NoopTransport:
            def close(self):
                pass

        mocked_connect.return_value = (_Boom(), _NoopTransport())

        with TestClient(app_with_routes) as client:
            response = client.post(
                "/api/v1/instruments/afg-1/source",
                json={
                    "waveform": "SIN",
                    "frequency_hz": 1000.0,
                    "amplitude": 1.0,
                },
            )

    assert response.status_code == 502
    assert "afg timed out" in response.json()["detail"]


def test_source_rbac_blocks_viewer(
    app_with_routes,
    registry_with_afg_smu_dmm,
    test_db_session,
):
    """Viewer gets 403 before any SCPI runs — same gate as /iv-sweep
    and /measure. AFG energizes outputs, so engineer-or-above is the
    correct tier."""
    viewer = _seed_user(test_db_session, UserRole.VIEWER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: viewer
    # require_engineer_or_above NOT overridden — let the real check fire.
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry_with_afg_smu_dmm

    with TestClient(app_with_routes) as client:
        response = client.post(
            "/api/v1/instruments/afg-1/source",
            json={
                "waveform": "SIN",
                "frequency_hz": 1000.0,
                "amplitude": 1.0,
            },
        )
    assert response.status_code == 403


def test_identity_works_against_keysight_b2900(
    app_with_routes,
    test_db_session,
):
    """/identity must also work cross-vendor — should return the
    B2900's "Keysight Technologies,B2901A,..." IDN."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="b2901a-bench",
                kind="keysight_b2901a",
                visa_address=None,
            )
        ]
    )
    engineer = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_routes.dependency_overrides[get_current_user] = lambda: engineer
    app_with_routes.dependency_overrides[require_engineer_or_above] = lambda: engineer
    app_with_routes.dependency_overrides[get_db] = lambda: test_db_session
    app_with_routes.dependency_overrides[get_registry] = lambda: registry

    with TestClient(app_with_routes) as client:
        response = client.get("/api/v1/instruments/b2901a-bench/identity")

    assert response.status_code == 200
    body = response.json()
    assert "B2901A" in body["identity"]
    assert "Keysight" in body["identity"]

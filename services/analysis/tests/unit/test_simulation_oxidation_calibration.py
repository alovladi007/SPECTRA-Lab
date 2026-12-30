"""Endpoint tests for the de-faked oxidation + calibration simulations.

Phase 2 (backend truth). Both endpoints previously returned hardcoded
fiction — oxidation a linear `+0.5 nm/step` ramp with constant Deal-Grove
params, calibration a constant `rmse=2.5 / r²=0.98` regardless of input.
These tests prove the outputs now (a) follow the real Deal-Grove physics and
(b) genuinely vary with the data.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# The simulation router is pure-compute but auth-gated router-wide (see
# test_compute_routers_auth.py for the rejection path); stub the user so
# these tests exercise the physics.
from app.api.v1.simulation.routers import router as simulation_router
from services.shared.db.deps import get_current_user


@pytest.fixture()
def client() -> TestClient:
    app = FastAPI()
    app.include_router(simulation_router, prefix="/api/v1")
    app.dependency_overrides[get_current_user] = lambda: object()
    return TestClient(app)


# ---------------------------------------------------------------------------
# Oxidation — real Deal-Grove model
# ---------------------------------------------------------------------------


def test_oxidation_growth_is_parabolic_not_linear(client: TestClient):
    r = client.post(
        "/api/v1/simulation/oxidation",
        json={"temperature": 1000.0, "time": 240.0, "ambient": "dry", "pressure": 1.0},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    prof = body["thickness_profile"]
    assert prof[0] == pytest.approx(0.0, abs=1e-6)
    assert prof[-1] > 0
    assert body["final_thickness"] == pytest.approx(prof[-1])
    # Parabolic regime: the per-step increment must SHRINK over time (a linear
    # ramp — the old stub — would have constant increments).
    first_step = prof[1] - prof[0]
    last_step = prof[-1] - prof[-2]
    assert last_step < first_step, "growth should decelerate (parabolic), not be linear"
    # Real Arrhenius rate constants, not the old hardcoded 0.1 / 0.5.
    dg = body["deal_grove_params"]
    assert dg["B_um2_per_hr"] != 0.1 and dg["B_over_A_um_per_hr"] != 0.5


def test_oxidation_wet_grows_faster_than_dry(client: TestClient):
    """Wet oxidation is much faster than dry at the same T/t — a physics
    invariant the real model must respect (and the old constant stub could not)."""
    common = {"temperature": 1000.0, "time": 60.0, "pressure": 1.0}
    dry = client.post("/api/v1/simulation/oxidation", json={**common, "ambient": "dry"}).json()
    wet = client.post("/api/v1/simulation/oxidation", json={**common, "ambient": "wet"}).json()
    assert wet["final_thickness"] > dry["final_thickness"]


def test_oxidation_rejects_bad_ambient(client: TestClient):
    r = client.post(
        "/api/v1/simulation/oxidation",
        json={"temperature": 1000.0, "time": 60.0, "ambient": "plasma"},
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Calibration — real least-squares fit
# ---------------------------------------------------------------------------


def _ox_point(T, t, measured):
    return {"temperature": T, "time": t, "measured_value": measured}


def test_calibration_recovers_known_linear_relationship(client: TestClient):
    """Feed measured = scale·model + offset for a known scale/offset; the fit
    must recover them with r²≈1."""
    # First get the model's own predictions to build perfectly-linear measured data.
    pts = [(1000, 30), (1000, 60), (1000, 120), (1100, 60), (1100, 120)]
    model_vals = []
    for T, t in pts:
        body = client.post(
            "/api/v1/simulation/oxidation",
            json={"temperature": T, "time": t, "ambient": "dry"},
        ).json()
        model_vals.append(body["final_thickness"])
    measured = [1.3 * m + 4.0 for m in model_vals]

    r = client.post(
        "/api/v1/simulation/calibrate",
        json={
            "model_type": "oxidation",
            "calibration_data": [_ox_point(T, t, m) for (T, t), m in zip(pts, measured)],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["calibrated_params"]["scale"] == pytest.approx(1.3, rel=1e-3)
    assert body["calibrated_params"]["offset"] == pytest.approx(4.0, abs=1e-2)
    assert body["r_squared"] == pytest.approx(1.0, abs=1e-6)
    assert body["rmse"] < 1e-6


def test_calibration_output_varies_with_input(client: TestClient):
    """The dead giveaway of the old stub: rmse/r² were constant (2.5/0.98).
    Two different datasets must yield different fit quality."""
    clean = [_ox_point(1000, t, 0.9 * t) for t in (30, 60, 90, 120)]
    noisy = [
        _ox_point(1000, 30, 20.0),
        _ox_point(1000, 60, 80.0),
        _ox_point(1000, 90, 35.0),
        _ox_point(1000, 120, 140.0),
    ]
    a = client.post(
        "/api/v1/simulation/calibrate",
        json={"model_type": "oxidation", "calibration_data": clean},
    ).json()
    b = client.post(
        "/api/v1/simulation/calibrate",
        json={"model_type": "oxidation", "calibration_data": noisy},
    ).json()
    assert (a["rmse"], a["r_squared"]) != (b["rmse"], b["r_squared"])
    assert not (a["rmse"] == 2.5 and a["r_squared"] == 0.98)


def test_calibration_requires_two_points(client: TestClient):
    r = client.post(
        "/api/v1/simulation/calibrate",
        json={"model_type": "oxidation", "calibration_data": [_ox_point(1000, 60, 50.0)]},
    )
    assert r.status_code == 400


def test_calibration_rejects_unknown_model_type(client: TestClient):
    r = client.post(
        "/api/v1/simulation/calibrate",
        json={
            "model_type": "voodoo",
            "calibration_data": [_ox_point(1000, 60, 50.0), _ox_point(1100, 60, 80.0)],
        },
    )
    assert r.status_code == 400


def test_diffusion_depth_and_background_crossing(client: TestClient):
    """Compare the µm response against a closed-form junction calculated in cm."""
    import math
    from scipy.special import erfcinv

    params = {"temperature": 1000, "time": 30, "depth": 1.0, "grid_points": 1000}
    result = client.post("/api/v1/simulation/diffusion", json=params)
    assert result.status_code == 200, result.text
    body = result.json()
    D = 0.76 * math.exp(-3.46 / (8.617333e-5 * 1273.15))
    x_um = 1e4 * 2 * math.sqrt(D * 1800) * erfcinv(1e15 / (1e20 - 1e15))
    assert body["profile"]["depth"][-1] == 1.0
    assert body["junction_depth"] == pytest.approx(x_um, rel=1e-4)
    shallow = client.post("/api/v1/simulation/diffusion", json={**params, "depth": 0.05})
    assert shallow.json()["junction_depth"] is None

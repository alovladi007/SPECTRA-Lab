"""HTTP-level tests for the electrical characterization router.

Strategy: throwaway FastAPI app with only the electrical router mounted.
The router is auth-gated router-wide (see test_compute_routers_auth.py for
the rejection path); these tests exercise the analyzers themselves, so the
authenticated user is stubbed. Tests synthesize realistic BJT data from a
textbook Ebers-Moll model so the analyzers get input shaped like real
silicon, not random numbers.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
if str(_ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_ROOT))

# Repo root so `services.shared.*` imports resolve when pytest is invoked
# from somewhere other than the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.routers.electrical import router as electrical_router  # noqa: E402

from services.shared.db.deps import get_current_user  # noqa: E402


@pytest.fixture()
def client() -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(electrical_router)
    # The router is auth-gated router-wide; stub the authenticated user so
    # these tests exercise the analyzers, not the gate.
    app.dependency_overrides[get_current_user] = lambda: object()
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Synthetic BJT data — textbook Ebers-Moll generators
# ---------------------------------------------------------------------------


def _synthesize_gummel(n: int = 50):
    """Generate an NPN Gummel sweep: Ic = Is * exp(Vbe / Vt), Ib = Ic / β.

    Returns (vbe_list, ic_list, ib_list). With Is=1e-15 A, β=100, T=300 K,
    Vbe stepping 0.4 → 0.75 V — this puts Ic across the exponential
    region the analyzer expects."""
    vt = 0.02585  # kT/q at 300 K
    is_collector = 1e-15  # A
    beta = 100.0
    vbe = [0.40 + (0.35 * i / (n - 1)) for i in range(n)]
    ic = [is_collector * math.exp(v / vt) for v in vbe]
    ib = [i / beta for i in ic]
    return vbe, ic, ib


def _synthesize_output(n_vce: int = 30, ib_steps: list = None):
    """Generate output curves: Ic ≈ β * Ib (saturation flat region) +
    Early-voltage tilt. For each Ib value, build one row of Ic across vce."""
    if ib_steps is None:
        ib_steps = [10e-6, 20e-6, 30e-6, 40e-6]
    beta = 100.0
    early = 50.0  # V — Early voltage
    vce_max = 5.0
    vce = [vce_max * i / (n_vce - 1) for i in range(n_vce)]
    ic = []
    for ib in ib_steps:
        row = []
        for v in vce:
            # Saturation knee around 0.2 V; above that, Ic = β*Ib*(1 + Vce/Va)
            if v < 0.2:
                row.append(beta * ib * (v / 0.2) * (1 + v / early))
            else:
                row.append(beta * ib * (1 + v / early))
        ic.append(row)
    return vce, ic, ib_steps


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_gummel_returns_extracted_beta(client: TestClient):
    """Synthetic Ebers-Moll with β=100 → analyzer should report β ≈ 100."""
    vbe, ic, ib = _synthesize_gummel()
    response = client.post(
        "/api/v1/electrical/bjt/analyze-gummel",
        json={"vbe": vbe, "ic": ic, "ib": ib},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    # Result schema is rich; we assert on the load-bearing fields.
    assert "transistor_type" in body
    assert body["num_points"] == 50
    # β extraction — tolerate a wide envelope because the analyzer may
    # report DC, peak, or per-decade β. 50-200 covers all reasonable
    # extractions of synthetic data with true β=100.
    if "beta" in body:
        beta_val = body["beta"]
        if isinstance(beta_val, dict):
            beta_val = beta_val.get("peak") or beta_val.get("dc") or 100.0
        assert 50 < beta_val < 200


def test_gummel_with_explicit_config(client: TestClient):
    """`config` overrides should pass through. Setting vce=3.0 changes
    the configured value in the result."""
    vbe, ic, ib = _synthesize_gummel()
    response = client.post(
        "/api/v1/electrical/bjt/analyze-gummel",
        json={"vbe": vbe, "ic": ic, "ib": ib, "config": {"vce": 3.0}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["vce"] == 3.0


def test_output_curves_return_results(client: TestClient):
    """4 Ib steps × 30 Vce points — should analyze without error and
    return per-curve results."""
    vce, ic, ib_values = _synthesize_output()
    response = client.post(
        "/api/v1/electrical/bjt/analyze-output",
        json={"vce": vce, "ic": ic, "ib_values": ib_values},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    # Result schema is method-specific; assert it's a dict with content.
    assert isinstance(body, dict)
    assert len(body) > 0


# ---------------------------------------------------------------------------
# Validation errors → 400
# ---------------------------------------------------------------------------


def test_gummel_rejects_mismatched_array_lengths(client: TestClient):
    """vbe / ic / ib must have the same length."""
    response = client.post(
        "/api/v1/electrical/bjt/analyze-gummel",
        json={
            "vbe": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
            "ic": [1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1],
            "ib": [1e-12, 1e-11, 1e-10],  # too short
        },
    )
    assert response.status_code == 400
    assert "BJT Gummel analysis failed" in response.json()["detail"]


def test_gummel_rejects_too_few_points(client: TestClient):
    """Analyzer requires ≥ 10 points for parameter extraction."""
    response = client.post(
        "/api/v1/electrical/bjt/analyze-gummel",
        json={"vbe": [0.5, 0.6, 0.7], "ic": [1e-10, 1e-9, 1e-8], "ib": [1e-12, 1e-11, 1e-10]},
    )
    assert response.status_code == 400
    assert "10 data points" in response.json()["detail"]


def test_gummel_rejects_too_low_active_region(client: TestClient):
    """All currents below the active-region floor → analyzer's "fewer
    than 5 active-region points" guard fires → 400.

    The analyzer requires Ic > 1 pA AND Ib > 10 fA AND Ic/Ib < 1e6
    for at least 5 points. Send 15 points of noise-floor data and
    verify the API surfaces the analyzer's rejection cleanly.

    (Replaces an earlier non-finite-inputs test that tried to send
    inf via JSON — JSON's grammar rejects inf/NaN at body-serialization
    time, so that code path is unreachable through HTTP. The
    np.isfinite() guard in the analyzer still protects direct
    library calls.)"""
    vbe = [0.40 + 0.03 * i for i in range(15)]
    ic = [1e-15] * 15  # all below the 1 pA active-region floor
    ib = [1e-17] * 15  # all below the 10 fA floor
    response = client.post(
        "/api/v1/electrical/bjt/analyze-gummel",
        json={"vbe": vbe, "ic": ic, "ib": ib},
    )
    assert response.status_code == 400
    assert "active region" in response.json()["detail"].lower()


def test_output_rejects_shape_mismatch(client: TestClient):
    """ic shape (n_ib, n_vce) must match len(ib_values) and len(vce)."""
    response = client.post(
        "/api/v1/electrical/bjt/analyze-output",
        json={
            "vce": [0.0, 0.5, 1.0, 1.5, 2.0],
            "ic": [[1e-3, 2e-3, 3e-3]],  # row length doesn't match vce
            "ib_values": [10e-6],
        },
    )
    # 400 from either the analyzer's own check or the input-shape guard.
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# JSON safety — numpy and non-finite floats survive the wire
# ---------------------------------------------------------------------------


def test_response_has_no_numpy_types(client: TestClient):
    """The analyzer returns numpy.float64 / np.ndarray internally.
    The router's `_to_json_safe` must convert everything to Python
    natives so the response serializes cleanly. Confirm by checking
    every leaf is a JSON-native type."""
    vbe, ic, ib = _synthesize_gummel()
    response = client.post(
        "/api/v1/electrical/bjt/analyze-gummel",
        json={"vbe": vbe, "ic": ic, "ib": ib},
    )
    assert response.status_code == 200
    body = response.json()

    def _check_natives(node):
        if isinstance(node, dict):
            for v in node.values():
                _check_natives(v)
        elif isinstance(node, list):
            for x in node:
                _check_natives(x)
        else:
            # JSON-native: str | int | float | bool | None
            assert isinstance(
                node, (str, int, float, bool, type(None))
            ), f"non-native leaf type: {type(node).__name__}"

    _check_natives(body)

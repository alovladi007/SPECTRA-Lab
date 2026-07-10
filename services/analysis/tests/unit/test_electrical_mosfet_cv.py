"""HTTP-level tests for the MOSFET + CV electrical endpoints.

Mirrors test_electrical_router.py (PR #37 for BJT). Synthesizes data
from textbook MOSFET square-law and Schottky 1/C² models so the
extractors get inputs shaped like real silicon.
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
    # The router is auth-gated router-wide (see test_compute_routers_auth.py);
    # stub the authenticated user so these tests exercise the extractors.
    app.dependency_overrides[get_current_user] = lambda: object()
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# MOSFET transfer synthetic data
# ---------------------------------------------------------------------------


def _synthesize_nmos_transfer(vth: float = 0.7, k: float = 2e-4):
    """Textbook long-channel NMOS sweep: subthreshold below Vth,
    saturation/linear regions above. V_DS=1.5 V, V_GS from 0 to 3 V."""
    vds = 1.5
    vgs = [round(0.1 * i, 3) for i in range(31)]
    ic = []
    for v in vgs:
        if v < vth:
            # Smooth exponential subthreshold floor.
            ic.append(1e-12 * math.exp(10 * (v - vth)))
        elif vds < v - vth:
            # Linear region.
            ic.append(k * 10 * ((v - vth) * vds - vds**2 / 2))
        else:
            # Saturation.
            ic.append(0.5 * k * 10 * (v - vth) ** 2)
    return vgs, ic, vds


# ---------------------------------------------------------------------------
# MOSFET transfer endpoint
# ---------------------------------------------------------------------------


def test_mosfet_transfer_extracts_vth(client: TestClient):
    """Vth ≈ 0.7 V from a textbook square-law NMOS sweep."""
    vgs, ic, vds = _synthesize_nmos_transfer(vth=0.7)
    response = client.post(
        "/api/v1/electrical/mosfet/analyze-transfer",
        json={
            "device_type": "n-mos",
            "voltage_gate": vgs,
            "current_drain": ic,
            "vds_fixed": vds,
            "width": 10e-6,
            "length": 1e-6,
            "oxide_thickness": 5e-9,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["device_type"] == "n-mos"
    assert body["num_points"] == 31
    assert abs(body["threshold_voltage"] - 0.7) < 0.05
    assert body["fit_r2"] > 0.99
    assert body["on_off_ratio"] > 1e8


def test_mosfet_transfer_pmos(client: TestClient):
    """p-MOS uses the same square-law with negative V_GS, negative I_D.
    Build synthetic by negating both."""
    vgs_n, ic_n, vds = _synthesize_nmos_transfer(vth=0.7)
    vgs = [-v for v in vgs_n]
    ic = [-i for i in ic_n]
    response = client.post(
        "/api/v1/electrical/mosfet/analyze-transfer",
        json={
            "device_type": "p-mos",
            "voltage_gate": vgs,
            "current_drain": ic,
            "vds_fixed": -vds,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    # p-MOS Vth is negative.
    assert abs(body["threshold_voltage"] + 0.7) < 0.05


def test_mosfet_transfer_rejects_mismatched_arrays(client: TestClient):
    response = client.post(
        "/api/v1/electrical/mosfet/analyze-transfer",
        json={
            "device_type": "n-mos",
            "voltage_gate": [0.1 * i for i in range(15)],
            "current_drain": [1e-6, 1e-5, 1e-4],
            "vds_fixed": 1.5,
        },
    )
    assert response.status_code == 400
    assert "MOSFET transfer analysis failed" in response.json()["detail"]


def test_mosfet_transfer_rejects_too_few_points(client: TestClient):
    response = client.post(
        "/api/v1/electrical/mosfet/analyze-transfer",
        json={
            "device_type": "n-mos",
            "voltage_gate": [0.1, 0.5, 1.0],
            "current_drain": [1e-12, 1e-6, 1e-3],
            "vds_fixed": 1.5,
        },
    )
    assert response.status_code == 400
    assert "10 data points" in response.json()["detail"]


# ---------------------------------------------------------------------------
# MOSFET output endpoint
# ---------------------------------------------------------------------------


def test_mosfet_output_returns_results(client: TestClient):
    """4 V_GS values × 30 V_DS points — analyzer must return per-curve
    results with finite Cpk-style metrics."""
    vth = 0.7
    k = 2e-4
    wol = 10
    vds_arr = [round(0.1 * i, 3) for i in range(31)]  # 0..3 V
    vgs_steps = [1.0, 1.5, 2.0, 2.5]
    id_2d = []
    for vgs in vgs_steps:
        row = []
        for vds in vds_arr:
            if vds < vgs - vth:
                row.append(k * wol * ((vgs - vth) * vds - vds**2 / 2))
            else:
                row.append(0.5 * k * wol * (vgs - vth) ** 2 * (1 + 0.02 * vds))
        id_2d.append(row)
    response = client.post(
        "/api/v1/electrical/mosfet/analyze-output",
        json={
            "device_type": "n-mos",
            "voltage_drain_array": vds_arr,
            "current_drain": id_2d,
            "voltage_gate_array": vgs_steps,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["num_curves"] == 4
    assert len(body["curves"]) == 4
    assert body["quality_score"] > 0


def test_mosfet_output_rejects_shape_mismatch(client: TestClient):
    """current_drain shape must match (n_vgs, n_vds)."""
    response = client.post(
        "/api/v1/electrical/mosfet/analyze-output",
        json={
            "device_type": "n-mos",
            "voltage_drain_array": [0.0, 0.5, 1.0, 1.5, 2.0],
            "current_drain": [[1e-3, 2e-3, 3e-3]],  # row length doesn't match
            "voltage_gate_array": [1.0],
        },
    )
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# CV MOS endpoint
# ---------------------------------------------------------------------------


def test_cv_mos_returns_extracted_params(client: TestClient):
    """Synthetic MOS C-V trace: accumulation (high C, p-type at negative V)
    smoothly transitioning to inversion (low C at positive V) via sigmoid."""
    cox = 3.5e-10  # ~70 pF for 0.01 cm² of 50 nm SiO2
    v_arr = [round(-3 + 0.05 * i, 4) for i in range(121)]  # -3..3 V

    def c_at(v: float) -> float:
        return cox * (1.0 - 0.7 / (1 + math.exp(-3 * v)))

    cs = [c_at(v) for v in v_arr]
    response = client.post(
        "/api/v1/electrical/cv-profiling/analyze-mos",
        json={
            "voltage": v_arr,
            "capacitance": cs,
            "frequency": 1e6,
            "area": 1e-4,
            "substrate_type": "p-type",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["substrate_type"] == "p-type"
    assert body["num_points"] == 121
    # Cox extracted should match the accumulation plateau (1.05e-9 F/cm² in
    # this synthetic — close to but not exactly the assumed value due to
    # the sigmoid never fully saturating).
    assert body["oxide_capacitance"] > 0
    assert body["oxide_thickness"] > 0
    # Quality is a fixed heuristic for MOS C-V (no fit; extrema-based).
    assert body["quality_score"] >= 50


def test_cv_mos_rejects_too_few_points(client: TestClient):
    response = client.post(
        "/api/v1/electrical/cv-profiling/analyze-mos",
        json={
            "voltage": [-1.0, 0.0, 1.0],
            "capacitance": [3e-10, 2e-10, 1e-10],
        },
    )
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# CV Schottky endpoint
# ---------------------------------------------------------------------------


def test_cv_schottky_extracts_builtin_voltage_and_doping(client: TestClient):
    """Synthetic Schottky 1/C² = (2/(qεN_D A²)) (V_bi - V).
    Generate C(V) from chosen V_bi=0.75, N_D=1e22 m⁻³ (~1e16 cm⁻³)
    + reverse bias from -3 to -0.1 V, then probe extraction."""
    q = 1.602176634e-19
    eps_si = 11.7 * 8.854e-12
    n_d = 1e22
    v_bi = 0.75
    area_m2 = 1e-4 * 1e-4  # cm² → m²
    v_arr = [round(-3 + 0.05 * i, 4) for i in range(60)]  # -3 .. 0 V
    cs = []
    for v in v_arr:
        # Reverse bias: V < V_bi. 1/C² = 2(V_bi - V) / (q ε_si N_D A²)
        inv_c_sq = 2 * (v_bi - v) / (q * eps_si * n_d * area_m2**2)
        cs.append(1.0 / math.sqrt(inv_c_sq))
    response = client.post(
        "/api/v1/electrical/cv-profiling/analyze-schottky",
        json={
            "voltage": v_arr,
            "capacitance": cs,
            "area": 1e-4,
            "substrate_type": "n-type",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    # Both V_bi and N_D extracted from the linear fit on 1/C² — should
    # match the synthesis within a few percent.
    assert abs(body["builtin_voltage"] - 0.75) < 0.05
    assert abs(math.log10(body["doping_concentration"]) - math.log10(n_d)) < 0.05
    assert body["fit_r2"] > 0.999
    assert body["quality_score"] >= 99


def test_cv_schottky_rejects_zero_capacitance(client: TestClient):
    """A zero in the capacitance list would cause divide-by-zero in
    the 1/C² calculation — analyzer rejects upfront."""
    v_arr = [round(-3 + 0.05 * i, 4) for i in range(60)]
    cs = [1e-10] * 30 + [0.0] + [1e-10] * 29
    response = client.post(
        "/api/v1/electrical/cv-profiling/analyze-schottky",
        json={"voltage": v_arr, "capacitance": cs, "area": 1e-4},
    )
    assert response.status_code == 400
    assert "1/C²" in response.json()["detail"] or "Zero" in response.json()["detail"]


# ---------------------------------------------------------------------------
# JSON safety — endpoints must serialize cleanly
# ---------------------------------------------------------------------------


def test_response_has_no_numpy_types(client: TestClient):
    """Numpy float64 / int64 in the analyzer output must be coerced
    to Python natives before serialization (the _to_json_safe helper
    in the router runs over every response)."""
    vgs, ic, vds = _synthesize_nmos_transfer()
    response = client.post(
        "/api/v1/electrical/mosfet/analyze-transfer",
        json={
            "device_type": "n-mos",
            "voltage_gate": vgs,
            "current_drain": ic,
            "vds_fixed": vds,
        },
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
            assert isinstance(
                node, (str, int, float, bool, type(None))
            ), f"non-native leaf type: {type(node).__name__}"

    _check_natives(body)

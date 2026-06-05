"""Tests for the solar-cell I-V analysis (Phase 4).

Validates Voc / Isc / fill factor / efficiency against an ideal single-diode
curve with known parameters. Pure functions, no DB.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.methods.electrical.solar_cell import analyze_solar_cell


def _ideal_diode_iv(iph=0.035, i0=6.68e-9, n=1.5, vth=0.025852, vmax=0.65, points=400):
    """I(V) = Iph - I0 (exp(V/(n·Vth)) - 1) — an illuminated single-diode cell.
    With these params Voc≈0.60 V, Isc=Iph=0.035 A, FF≈0.77."""
    v = np.linspace(0.0, vmax, points)
    i = iph - i0 * (np.exp(v / (n * vth)) - 1.0)
    return v.tolist(), i.tolist()


def test_solar_cell_figures_of_merit():
    v, i = _ideal_diode_iv()
    res = analyze_solar_cell(v, i, cell_area_cm2=1.0, irradiance_w_cm2=0.1)

    # Isc = I(0) = Iph.
    assert math.isclose(res["isc_a"], 0.035, rel_tol=1e-3)
    # Voc where I crosses 0 — ~0.60 V for these diode params.
    assert 0.58 < res["voc_v"] < 0.62
    assert res["voc_measured"] is True
    # Fill factor in the physically sane range for an ideal cell at this Voc.
    assert 0.70 < res["fill_factor"] < 0.82
    # P_max must equal V_mp · I_mp and be consistent with FF·Voc·Isc.
    assert math.isclose(res["p_max_w"], res["v_mp_v"] * res["i_mp_a"], rel_tol=1e-9)
    assert math.isclose(
        res["p_max_w"], res["fill_factor"] * res["voc_v"] * res["isc_a"], rel_tol=1e-9
    )
    # Efficiency = P_max / (0.1 W/cm² · 1 cm²); ~16% for FF·Voc·Isc here.
    assert math.isclose(res["efficiency"], res["p_max_w"] / 0.1, rel_tol=1e-9)
    assert 12.0 < res["efficiency_percent"] < 20.0


def test_efficiency_none_without_area():
    v, i = _ideal_diode_iv()
    res = analyze_solar_cell(v, i)  # no area
    assert res["efficiency"] is None
    assert res["fill_factor"] is not None  # FF needs no area


def test_rejects_too_few_points():
    with pytest.raises(ValueError):
        analyze_solar_cell([0.0, 0.5], [0.03, 0.0])

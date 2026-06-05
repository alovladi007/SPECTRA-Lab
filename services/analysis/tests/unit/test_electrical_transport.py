"""Tests for the electrical transport methods (Phase 4): four-point probe + Hall.

Pins real textbook physics against hand-computed values. Pure functions, no DB.
"""

from __future__ import annotations

import math

import pytest

from app.methods.electrical.transport import (
    FPP_THIN_SHEET_FACTOR,
    four_point_probe,
    hall_effect,
)


def test_four_point_probe_sheet_resistance():
    # R_s = (π/ln2)·(V/I); V/I = 10 Ω -> R_s = 45.324 Ω/sq.
    res = four_point_probe(0.01, 0.001, thickness_cm=1e-4)
    assert math.isclose(res["sheet_resistance_ohm_sq"], FPP_THIN_SHEET_FACTOR * 10, rel_tol=1e-9)
    assert math.isclose(res["resistivity_ohm_cm"], res["sheet_resistance_ohm_sq"] * 1e-4)
    assert res["conductivity_s_cm"] > 0


def test_four_point_probe_rejects_zero_current():
    with pytest.raises(ValueError):
        four_point_probe(0.01, 0.0)


def test_hall_n_type_concentration_and_mobility():
    # V_H<0 -> n-type. Hand values: R_H=-2 cm³/C, n≈3.12e18 cm⁻³, μ≈441 cm²/Vs.
    res = hall_effect(-1e-3, 1e-3, 0.5, thickness_cm=1e-4, sheet_resistance_ohm_sq=45.324)
    assert res["carrier_type"].startswith("n-type")
    assert math.isclose(res["hall_coefficient_cm3_C"], -2.0, rel_tol=1e-3)
    assert math.isclose(res["carrier_concentration_cm3"], 3.12e18, rel_tol=2e-3)
    assert 430 < res["hall_mobility_cm2_Vs"] < 450


def test_hall_p_type_sign():
    res = hall_effect(+1e-3, 1e-3, 0.5, thickness_cm=1e-4)
    assert res["carrier_type"].startswith("p-type")
    assert res["hall_coefficient_cm3_C"] > 0
    # No resistivity / sheet resistance given -> mobility not computable.
    assert res["hall_mobility_cm2_Vs"] is None


def test_hall_rejects_zero_field():
    with pytest.raises(ValueError):
        hall_effect(1e-3, 1e-3, 0.0, thickness_cm=1e-4)

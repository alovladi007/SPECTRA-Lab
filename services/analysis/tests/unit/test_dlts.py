"""Tests for DLTS Arrhenius trap-energy extraction (Phase 4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.methods.electrical.dlts import GAMMA_SI_ELECTRONS, K_B_EV, analyze_dlts


def _synthetic_dlts(e_a=0.42, sigma=1e-15, gamma=GAMMA_SI_ELECTRONS):
    """e_n = γ·σ·T²·exp(-E_a/(k_B T)) over a typical DLTS temperature window."""
    t = np.linspace(150.0, 300.0, 12)
    e = gamma * sigma * t**2 * np.exp(-e_a / (K_B_EV * t))
    return t.tolist(), e.tolist()


def test_recovers_trap_energy_and_cross_section():
    t, e = _synthetic_dlts(e_a=0.42, sigma=1e-15)
    res = analyze_dlts(t, e)
    assert math.isclose(res["trap_energy_ev"], 0.42, rel_tol=1e-3)
    assert math.isclose(res["capture_cross_section_cm2"], 1e-15, rel_tol=5e-2)
    assert res["r_squared"] > 0.999


def test_recovers_deeper_trap():
    t, e = _synthetic_dlts(e_a=0.60, sigma=5e-16)
    res = analyze_dlts(t, e)
    assert math.isclose(res["trap_energy_ev"], 0.60, rel_tol=1e-3)


def test_rejects_too_few_points():
    with pytest.raises(ValueError):
        analyze_dlts([200.0, 250.0], [10.0, 100.0])


def test_rejects_non_positive():
    with pytest.raises(ValueError):
        analyze_dlts([200.0, 250.0, 300.0], [10.0, -5.0, 100.0])

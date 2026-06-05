"""Tests for EBIC diffusion length + microscopy surface-roughness (Phase 4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.methods.electrical.ebic import analyze_ebic
from app.methods.structural.profilometry import analyze_roughness


# --- EBIC ------------------------------------------------------------------


def test_ebic_recovers_diffusion_length():
    # I(x) = exp(-x/L), L = 2 µm; peak at x=0 decaying into the bulk.
    x = np.linspace(0.0, 12.0, 240)
    i = np.exp(-x / 2.0) + 0.001
    res = analyze_ebic(x.tolist(), i.tolist())
    assert math.isclose(res["diffusion_length_um"], 2.0, rel_tol=2e-2)
    assert res["r_squared"] > 0.999


def test_ebic_rejects_non_decaying():
    x = np.linspace(0, 10, 50)
    with pytest.raises(ValueError):
        analyze_ebic(x.tolist(), np.exp(x / 3.0).tolist())


# --- Roughness -------------------------------------------------------------


def test_roughness_square_wave_exact():
    # Alternating ±1 about zero mean: Ra=1, Rq=1, Rt=2.
    z = [1.0, -1.0] * 20
    res = analyze_roughness(z)
    assert math.isclose(res["ra"], 1.0, rel_tol=1e-9)
    assert math.isclose(res["rq"], 1.0, rel_tol=1e-9)
    assert math.isclose(res["rt_peak_to_valley"], 2.0, rel_tol=1e-9)


def test_roughness_sine_ra_rq():
    # Full-period sine, amplitude 1: Ra = 2/π ≈ 0.6366, Rq = 1/√2 ≈ 0.7071.
    x = np.linspace(0, 20 * np.pi, 4000)
    z = np.sin(x)
    res = analyze_roughness(z.tolist())
    assert math.isclose(res["ra"], 2.0 / math.pi, rel_tol=1e-2)
    assert math.isclose(res["rq"], 1.0 / math.sqrt(2.0), rel_tol=1e-2)


def test_roughness_rejects_too_few_points():
    with pytest.raises(ValueError):
        analyze_roughness([1.0, 2.0, 3.0])

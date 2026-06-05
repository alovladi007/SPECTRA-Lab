"""Tests for photoconductance-decay (PCD) lifetime extraction (Phase 4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.methods.electrical.pcd import analyze_pcd


def test_recovers_known_lifetime():
    # Δn(t) = exp(-t/τ), τ = 100 µs = 1e-4 s. Sweep 0..6τ.
    tau = 1e-4
    t = np.linspace(0.0, 6 * tau, 300)
    s = np.exp(-t / tau) + 0.001  # small dark floor
    res = analyze_pcd(t.tolist(), s.tolist())
    assert math.isclose(res["effective_lifetime_us"], 100.0, rel_tol=2e-2)
    assert res["r_squared"] > 0.999
    assert res["decay_rate_per_s"] > 0


def test_recovers_short_lifetime():
    tau = 1e-5  # 10 µs
    t = np.linspace(0.0, 6 * tau, 300)
    s = 5.0 * np.exp(-t / tau)
    res = analyze_pcd(t.tolist(), s.tolist())
    assert math.isclose(res["effective_lifetime_us"], 10.0, rel_tol=3e-2)


def test_rejects_non_decaying():
    t = np.linspace(0, 1e-4, 50)
    rising = np.exp(t / 1e-4)  # increasing -> not a decay
    with pytest.raises(ValueError):
        analyze_pcd(t.tolist(), rising.tolist())


def test_rejects_too_few_points():
    with pytest.raises(ValueError):
        analyze_pcd([0.0, 1.0], [1.0, 0.5])

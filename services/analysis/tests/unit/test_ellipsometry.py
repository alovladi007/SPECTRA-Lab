"""Test spectroscopic-ellipsometry pseudo-dielectric inversion (Phase 4).

Round-trip: pick a bulk index N=n+ik, compute (Ψ, Δ) with the Fresnel forward
model, invert, and confirm the recovered ⟨ε⟩ = N² and pseudo n,k match.
"""

from __future__ import annotations

import math

import pytest

from app.methods.optical.ellipsometry import analyze_ellipsometry, fresnel_psi_delta


def test_recovers_bulk_optical_constants():
    # Silicon at 633 nm: n≈3.88, k≈0.018  ->  ε1≈15.05, ε2≈0.14.
    n_true, k_true, angle = 3.88, 0.018, 70.0
    psi, delta = fresnel_psi_delta(n_true, k_true, angle)

    res = analyze_ellipsometry([psi], [delta], angle)
    # The two-phase inversion is exact for a bulk sample.
    assert math.isclose(res["n"][0], n_true, rel_tol=1e-3)
    assert math.isclose(res["k"][0], k_true, rel_tol=2e-2)
    assert math.isclose(res["eps1"][0], n_true**2 - k_true**2, rel_tol=1e-3)
    assert math.isclose(res["eps2"][0], 2 * n_true * k_true, rel_tol=2e-2)


def test_spectroscopic_arrays():
    angle = 65.0
    pairs = [fresnel_psi_delta(n, 0.1, angle) for n in (1.5, 2.0, 2.5, 3.0)]
    psi = [p for p, _ in pairs]
    delta = [d for _, d in pairs]
    res = analyze_ellipsometry(psi, delta, angle, wavelength_nm=[400, 500, 600, 700])
    assert res["n_points"] == 4
    for got, n_true in zip(res["n"], (1.5, 2.0, 2.5, 3.0)):
        assert math.isclose(got, n_true, rel_tol=2e-2)


def test_validation():
    with pytest.raises(ValueError):
        analyze_ellipsometry([45.0], [90.0], 0.0)  # bad angle
    with pytest.raises(ValueError):
        analyze_ellipsometry([45.0, 30.0], [90.0], 70.0)  # mismatched lengths

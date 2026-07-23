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


# ============================================================================
# Multilayer forward model + regression (Phase 6.5)
# ============================================================================

import numpy as np

from app.methods.optical.ellipsometry import fit_multilayer, stack_psi_delta


def test_zero_thickness_film_reduces_to_bulk_substrate():
    """A 0 nm film must be optically invisible: the stack (Ψ, Δ) equals the
    bare-substrate values from the exact bulk Fresnel model."""
    angle = 70.0
    lam = np.array([500.0, 632.8, 800.0])
    n_sub, k_sub = 3.85, 0.02
    film = (np.full_like(lam, 1.46, dtype=complex), 0.0)
    sub = np.full_like(lam, n_sub, dtype=complex) + 1j * k_sub
    psi, delta = stack_psi_delta(lam, angle, [film], sub)
    psi_bulk, delta_bulk = fresnel_psi_delta(n_sub, k_sub, angle)
    assert np.allclose(psi, psi_bulk, atol=1e-6)
    assert np.allclose(delta % 360.0, delta_bulk % 360.0, atol=1e-6)


def test_film_interference_oscillates_with_thickness():
    """Ψ(d) for a transparent film must oscillate (thin-film interference),
    with period λ/(2·n·cosθ_film) — the physics the two-phase inversion
    cannot express."""
    angle = 70.0
    lam = np.array([632.8])
    sub = np.array([3.85 + 0.02j])
    n_f = 1.46
    psis = []
    for d in np.arange(0.0, 500.0, 10.0):
        p, _ = stack_psi_delta(lam, angle, [(np.array([n_f + 0j]), d)], sub)
        psis.append(p[0])
    psis = np.asarray(psis)
    # Oscillation: multiple local extrema, substantial swing.
    swings = np.abs(np.diff(psis))
    assert psis.max() - psis.min() > 5.0
    sign_changes = np.sum(np.diff(np.sign(np.diff(psis))) != 0)
    assert sign_changes >= 2


def test_two_layer_stack_with_zero_top_reduces_to_single_layer():
    angle = 65.0
    lam = np.array([400.0, 550.0, 700.0])
    sub = np.full_like(lam, 3.9, dtype=complex) + 1j * 0.05
    inner = (np.full_like(lam, 1.46, dtype=complex), 120.0)
    top_zero = (np.full_like(lam, 2.0, dtype=complex), 0.0)
    psi_1, delta_1 = stack_psi_delta(lam, angle, [inner], sub)
    psi_2, delta_2 = stack_psi_delta(lam, angle, [top_zero, inner], sub)
    assert np.allclose(psi_1, psi_2, atol=1e-6)
    assert np.allclose(delta_1 % 360.0, delta_2 % 360.0, atol=1e-6)


def test_fit_recovers_known_film():
    """Generate Ψ/Δ for a known SiO2-like film on a known substrate, then fit
    from a perturbed initial guess — thickness must come back within 1 nm and
    the Cauchy A within 0.01. This is the capability the plan calls
    'multilayer n/k/thickness regression'."""
    angle = 70.0
    lam = np.linspace(400.0, 900.0, 41)
    d_true, a_true, b_true = 250.0, 1.45, 0.004
    sub = {"n": 3.85, "k": 0.02}
    sub_arr = np.full_like(lam, 3.85) + 1j * 0.02
    film_n = (a_true + b_true / (lam / 1000.0) ** 2) + 0j
    psi, delta = stack_psi_delta(lam, angle, [(film_n, d_true)], sub_arr)

    res = fit_multilayer(
        psi.tolist(),
        delta.tolist(),
        lam.tolist(),
        angle,
        layers=[{"thickness_nm": 200.0, "cauchy_a": 1.5, "cauchy_b_um2": 0.0}],
        substrate=sub,
    )
    assert res["success"]
    layer = res["layers"][0]
    assert abs(layer["thickness_nm"] - d_true) < 1.0
    assert abs(layer["cauchy_a"] - a_true) < 0.01
    assert res["rmse_psi_deg"] < 0.05
    assert res["rmse_delta_deg"] < 0.5


def test_fit_validation_errors():
    with pytest.raises(ValueError, match="same length"):
        fit_multilayer([70.0], [100.0, 101.0], [500.0], 70.0, [{}], {"n": 3.85})
    with pytest.raises(ValueError, match="at least 3"):
        fit_multilayer([70.0], [100.0], [500.0], 70.0, [{}], {"n": 3.85})
    with pytest.raises(ValueError, match="at least one layer"):
        fit_multilayer([70.0] * 3, [100.0] * 3, [400.0, 500.0, 600.0], 70.0, [], {"n": 3.85})
    with pytest.raises(ValueError, match="substrate"):
        fit_multilayer([70.0] * 3, [100.0] * 3, [400.0, 500.0, 600.0], 70.0, [{}], {})

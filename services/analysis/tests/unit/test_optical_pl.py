"""Test photoluminescence analysis (Phase 4 follow-up).

PL = emission-spectrum peak detection + wavelength→energy conversion. The
dominant peak's energy approximates the emission / band-gap energy.
"""

from __future__ import annotations

import math

import numpy as np

from app.methods.optical.spectroscopy import HC_EV_NM, analyze_pl


def _gauss(x, c, w, h):
    return h * np.exp(-0.5 * ((x - c) / w) ** 2)


def test_pl_dominant_peak_energy():
    # GaAs-ish emission near 870 nm (≈1.42 eV), plus a weaker peak.
    wl = np.linspace(700, 1000, 1200)
    intensity = _gauss(wl, 870.0, 8.0, 100.0) + _gauss(wl, 760.0, 6.0, 25.0)
    res = analyze_pl(wl.tolist(), intensity.tolist())

    assert res["kind"] == "pl"
    assert res["peak_count"] >= 2
    # Dominant (most intense) peak near the 870 nm emission (peak detection on
    # smoothed data can land a few nm off the true centre).
    assert 855.0 < res["dominant_peak_nm"] < 885.0
    # Reported dominant energy is exactly hc / dominant-peak-wavelength, and in
    # the right ballpark (~1.42 eV for GaAs-like emission).
    assert math.isclose(
        res["dominant_emission_energy_ev"], HC_EV_NM / res["dominant_peak_nm"], rel_tol=1e-9
    )
    assert 1.40 < res["dominant_emission_energy_ev"] < 1.45
    # Every peak carries an energy_ev = hc/λ.
    for p in res["peaks"]:
        assert math.isclose(p["energy_ev"], HC_EV_NM / p["x"], rel_tol=1e-9)

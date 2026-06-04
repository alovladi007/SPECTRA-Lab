"""Tests for the real optical-spectroscopy DSP (Phase 4).

These pin that the analysis recovers KNOWN physical quantities from synthetic
spectra — i.e. it's genuine signal processing, not the frontend's old
Math.random placeholders. Pure NumPy/SciPy, no DB → CI-safe.
"""

from __future__ import annotations

import numpy as np

from app.methods.optical.spectroscopy import (
    HC_EV_NM,
    analyze_peak_spectrum,
    analyze_uv_vis,
    detect_peaks,
    tauc_band_gap,
    transmittance_to_absorbance,
)


def _gauss(x, c, w, h):
    return h * np.exp(-0.5 * ((x - c) / w) ** 2)


def test_beer_lambert_transmittance_to_absorbance():
    # 10 %T -> A = 1, 1 %T -> A = 2, 100 %T -> A = 0
    a = transmittance_to_absorbance([100.0, 10.0, 1.0])
    assert np.allclose(a, [0.0, 1.0, 2.0], atol=1e-6)


def test_tauc_band_gap_recovers_known_eg():
    wl = np.linspace(300, 900, 600)
    E = HC_EV_NM / wl
    Eg = 2.0
    alpha = np.where(E > Eg, np.sqrt(np.clip(E - Eg, 0, None)) / E, 0.0)
    absorbance = alpha * 5.0 + 0.02
    res = tauc_band_gap(wl, absorbance, transition="direct")
    assert res is not None
    assert abs(res["band_gap_ev"] - Eg) < 0.1  # within 0.1 eV of the true gap


def test_uv_vis_detects_known_peaks():
    wl = np.linspace(300, 900, 600)
    absorbance = 0.1 + _gauss(wl, 450, 12, 1.0) + _gauss(wl, 650, 18, 0.6)
    res = analyze_uv_vis(wl, absorbance, signal_type="absorbance", compute_band_gap=False)
    centers = sorted(round(p["x"]) for p in res["peaks"][:2])
    assert centers == [450, 650]
    assert round(res["lambda_max_nm"]) == 450  # tallest peak


def test_ftir_peaks_from_transmittance_dips():
    wn = np.linspace(400, 4000, 1800)
    absorbance_like = _gauss(wn, 1050, 15, 40) + _gauss(wn, 1650, 20, 30) + _gauss(wn, 2900, 25, 50)
    res = analyze_peak_spectrum(wn, absorbance_like, kind="ftir", x_label="wavenumber_cm-1")
    found = sorted(round(p["x"]) for p in res["peaks"][:3])
    assert all(abs(f - t) <= 3 for f, t in zip(found, [1050, 1650, 2900]))


def test_detect_peaks_validates_input():
    import pytest

    with pytest.raises(ValueError):
        detect_peaks([1, 2, 3], [1, 2, 3, 4])  # mismatched lengths


def test_analyze_uv_vis_rejects_bad_signal_type():
    import pytest

    with pytest.raises(ValueError):
        analyze_uv_vis(np.linspace(300, 900, 10), np.ones(10), signal_type="bogus")

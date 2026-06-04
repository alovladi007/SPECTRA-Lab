"""Tests for the XRD analysis wrapper (Phase 4 structural).

Proves real crystallography: synthetic Si-powder peaks are located at the right
2θ and Bragg's law recovers the correct d-spacings (Si(111) 3.135 Å, (220)
1.920 Å, (311) 1.637 Å), and the Scherrer estimate returns a physical
crystallite size. Pure NumPy/SciPy, no DB → CI-safe.
"""

from __future__ import annotations

import numpy as np

from app.methods.structural.xrd_service import CU_KALPHA_ANGSTROM, analyze_xrd


def _gauss(x, c, w, h):
    return h * np.exp(-0.5 * ((x - c) / w) ** 2)


def _si_pattern():
    tt = np.linspace(20.0, 80.0, 3000)
    inten = (
        _gauss(tt, 28.44, 0.15, 1000)  # Si(111)
        + _gauss(tt, 47.30, 0.18, 600)  # Si(220)
        + _gauss(tt, 56.12, 0.20, 400)  # Si(311)
        + 5.0
    )
    return tt, inten


def test_xrd_finds_si_peaks_and_bragg_d_spacings():
    tt, inten = _si_pattern()
    res = analyze_xrd(tt, inten, wavelength_angstrom=CU_KALPHA_ANGSTROM)
    peaks = sorted(res["peaks"], key=lambda p: p["two_theta"])
    assert len(peaks) >= 3

    pos = [p["two_theta"] for p in peaks[:3]]
    assert abs(pos[0] - 28.44) < 0.2
    assert abs(pos[1] - 47.30) < 0.2
    assert abs(pos[2] - 56.12) < 0.2

    # Bragg's law d-spacings for Si reflections.
    d = [p["d_spacing"] for p in peaks[:3]]
    assert abs(d[0] - 3.135) < 0.03
    assert abs(d[1] - 1.920) < 0.03
    assert abs(d[2] - 1.637) < 0.03


def test_xrd_crystallite_size_is_physical():
    tt, inten = _si_pattern()
    res = analyze_xrd(tt, inten)
    size = res["crystallite_size_nm"]["mean_size"]
    assert 0.5 < size < 1000  # physically reasonable Scherrer estimate (nm)


def test_xrd_validates_input():
    import pytest

    with pytest.raises(ValueError):
        analyze_xrd([1, 2, 3], [1, 2, 3])  # < 5 points
    with pytest.raises(ValueError):
        analyze_xrd(np.linspace(20, 80, 10), np.ones(9))  # mismatched lengths

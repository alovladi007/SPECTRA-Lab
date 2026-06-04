"""Thin, testable wrapper around the real XRDAnalyzer (xrd_analysis.py).

Exposes a single `analyze_xrd()` that takes a raw diffraction pattern and returns
detected peaks (with Bragg d-spacings) plus a Scherrer crystallite-size estimate
— the genuine crystallography already implemented in XRDAnalyzer, made callable
from an API endpoint and unit-testable. No DB / framework imports.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .xrd_analysis import XRDAnalyzer, XRDPattern

# Cu Kα1 — the most common lab X-ray source.
CU_KALPHA_ANGSTROM = 1.5406


def analyze_xrd(
    two_theta: Sequence[float],
    intensity: Sequence[float],
    wavelength_angstrom: float = CU_KALPHA_ANGSTROM,
    prominence: float = 0.05,
) -> Dict[str, object]:
    """Analyze an XRD pattern.

    Args:
        two_theta: 2θ angles (degrees).
        intensity: measured intensity (counts).
        wavelength_angstrom: X-ray wavelength (Å); default Cu Kα1.
        prominence: peak prominence on the max-normalised pattern.

    Returns peaks (2θ, d-spacing Å, intensity, FWHM°, area) and a Scherrer
    crystallite-size summary (nm).
    """
    tt = np.asarray(two_theta, dtype=float)
    inten = np.asarray(intensity, dtype=float)
    if tt.ndim != 1 or tt.size < 5:
        raise ValueError("two_theta must be a 1-D array with at least 5 points")
    if tt.size != inten.size:
        raise ValueError("two_theta and intensity must be the same length")
    if not (np.all(np.isfinite(tt)) and np.all(np.isfinite(inten))):
        raise ValueError("two_theta/intensity contain non-finite values")
    if wavelength_angstrom <= 0:
        raise ValueError("wavelength_angstrom must be positive")

    # FWHM scaling in XRDAnalyzer uses pattern.step_size, so derive it from the
    # actual angular sampling rather than the 0.02° default.
    diffs = np.diff(np.sort(tt))
    step = float(np.median(diffs)) if diffs.size and np.median(diffs) > 0 else 0.02

    pattern = XRDPattern(
        two_theta=tt,
        intensity=inten,
        wavelength=float(wavelength_angstrom),
        step_size=step,
    )
    analyzer = XRDAnalyzer()
    peaks = analyzer.find_peaks(pattern, prominence=prominence)
    crystallite = analyzer.calculate_crystallite_size(peaks, float(wavelength_angstrom))

    return {
        "wavelength_angstrom": float(wavelength_angstrom),
        "peaks": [
            {
                "two_theta": float(p.position),
                "d_spacing": float(p.d_spacing),
                "intensity": float(p.intensity),
                "fwhm": float(p.fwhm),
                "area": float(p.area),
            }
            for p in peaks
        ],
        "peak_count": len(peaks),
        "crystallite_size_nm": {
            k: (float(v) if isinstance(v, (int, float)) else [float(s) for s in v])
            for k, v in crystallite.items()
        },
        "summary": {
            "two_theta_min": float(tt.min()),
            "two_theta_max": float(tt.max()),
            "n_points": int(tt.size),
        },
    }

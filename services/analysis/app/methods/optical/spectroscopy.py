"""Real optical-spectroscopy analysis (UV-Vis-NIR, FTIR, Raman).

Pure NumPy/SciPy functions — no DB / framework imports — so they're unit-testable
in isolation and reusable. This replaces the frontend's locally-generated
`Math.random` spectra with genuine signal processing:

  * Transmittance → absorbance via Beer-Lambert (A = -log10 T).
  * Peak detection via scipy.signal.find_peaks with prominence + width (FWHM).
  * Savitzky-Golay smoothing and a rolling-minimum baseline estimate.
  * Optical band gap from a Tauc plot ((αhν)^n vs hν) with a linear fit over the
    steep absorption edge — the standard method for semiconductor thin films.

Nothing here is hardcoded; every returned number is derived from the input
spectrum.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import find_peaks, peak_widths, savgol_filter

# Planck constant × speed of light, in eV·nm (so E[eV] = HC_EV_NM / λ[nm]).
HC_EV_NM = 1239.841984


def _as_float_array(x: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size < 5:
        raise ValueError(f"{name} must have at least 5 points (got {arr.size})")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def transmittance_to_absorbance(transmittance: Sequence[float], percent: bool = True) -> np.ndarray:
    """A = -log10(T). `percent=True` treats input as 0–100 %T."""
    t = np.asarray(transmittance, dtype=float)
    t = t / 100.0 if percent else t
    # Clip to a small positive floor so log10 is finite for 0 %T.
    t = np.clip(t, 1e-6, 1.0)
    return -np.log10(t)


def smooth(y: Sequence[float], window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing; window auto-shrunk (odd) for short signals."""
    y = np.asarray(y, dtype=float)
    w = min(window, y.size if y.size % 2 == 1 else y.size - 1)
    if w <= polyorder:
        return y.copy()
    if w % 2 == 0:
        w -= 1
    return savgol_filter(y, w, polyorder)


def estimate_baseline(y: Sequence[float], window: int = 51) -> np.ndarray:
    """Rolling-minimum baseline (a cheap, robust proxy for ALS for demo/QC)."""
    y = np.asarray(y, dtype=float)
    n = y.size
    w = max(3, min(window, n))
    half = w // 2
    base = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        base[i] = y[lo:hi].min()
    # Lightly smooth the baseline so it doesn't track noise spikes.
    return smooth(base, window=min(w if w % 2 else w - 1, 21), polyorder=2)


def detect_peaks(
    x: Sequence[float],
    y: Sequence[float],
    prominence: Optional[float] = None,
    max_peaks: int = 25,
) -> List[Dict[str, float]]:
    """Find peaks in (x, y). Returns a list sorted by descending prominence, each
    with x position, height, prominence and FWHM (in x units)."""
    xa = _as_float_array(x, "x")
    ya = _as_float_array(y, "y")
    if xa.size != ya.size:
        raise ValueError("x and y must be the same length")

    span = float(ya.max() - ya.min())
    if prominence is None:
        prominence = max(span * 0.05, 1e-9)  # 5 % of dynamic range

    idx, props = find_peaks(ya, prominence=prominence)
    if idx.size == 0:
        return []

    # FWHM at half prominence, converted from sample-index width to x units.
    widths, _, _, _ = peak_widths(ya, idx, rel_height=0.5)
    dx = float(np.median(np.diff(xa))) if xa.size > 1 else 1.0

    peaks = []
    for k, i in enumerate(idx):
        peaks.append(
            {
                "x": float(xa[i]),
                "height": float(ya[i]),
                "prominence": float(props["prominences"][k]),
                "fwhm": float(abs(widths[k] * dx)),
            }
        )
    peaks.sort(key=lambda p: p["prominence"], reverse=True)
    return peaks[:max_peaks]


def tauc_band_gap(
    wavelength_nm: Sequence[float],
    absorbance: Sequence[float],
    transition: str = "direct",
) -> Optional[Dict[str, float]]:
    """Estimate the optical band gap (eV) from a Tauc plot.

    Plots (αhν)^n vs photon energy hν (n=2 direct-allowed, n=1/2 indirect),
    finds the steepest segment of the absorption edge, fits a line there, and
    returns its x-intercept as Eg. `absorbance` is used as a proxy for α (valid
    up to a constant for fixed path length, which doesn't affect the intercept).

    Returns None if no positive-slope edge can be identified.
    """
    wl = _as_float_array(wavelength_nm, "wavelength_nm")
    a = _as_float_array(absorbance, "absorbance")
    if wl.size != a.size:
        raise ValueError("wavelength_nm and absorbance must be the same length")

    n = 2.0 if transition == "direct" else 0.5
    energy = HC_EV_NM / wl  # eV
    alpha = np.clip(a, 0.0, None)
    y = (alpha * energy) ** n

    # Sort by ascending energy for a monotonic x-axis.
    order = np.argsort(energy)
    e = energy[order]
    yv = y[order]

    # Slope across a small window; the absorption edge is the steepest rise.
    if e.size < 7:
        return None
    win = max(3, e.size // 20)
    slopes = np.gradient(smooth(yv, window=min(11, e.size | 1), polyorder=2), e)
    i_edge = int(np.argmax(slopes))
    if slopes[i_edge] <= 0:
        return None

    lo = max(0, i_edge - win)
    hi = min(e.size, i_edge + win + 1)
    if hi - lo < 3:
        return None
    m, b = np.polyfit(e[lo:hi], yv[lo:hi], 1)
    if m <= 0:
        return None
    eg = -b / m  # x-intercept: (αhν)^n = 0
    if not math.isfinite(eg) or eg <= 0 or eg > 6.0:
        return None
    return {"band_gap_ev": float(eg), "transition": transition, "n": n}


def analyze_uv_vis(
    wavelength_nm: Sequence[float],
    signal: Sequence[float],
    signal_type: str = "transmittance",
    compute_band_gap: bool = True,
    transition: str = "direct",
) -> Dict[str, object]:
    """Analyze a UV-Vis-NIR spectrum.

    signal_type: 'transmittance' (%), 'absorbance', or 'reflectance' (%).
    Returns absorbance, detected peaks, an optional Tauc band gap, and summary.
    """
    wl = _as_float_array(wavelength_nm, "wavelength_nm")
    sig = _as_float_array(signal, "signal")
    if wl.size != sig.size:
        raise ValueError("wavelength_nm and signal must be the same length")

    if signal_type == "absorbance":
        absorbance = sig.copy()
    elif signal_type == "transmittance":
        absorbance = transmittance_to_absorbance(sig, percent=sig.max() > 1.5)
    elif signal_type == "reflectance":
        # Kubelka-Munk-ish: treat (1-R) as an absorbance-like quantity.
        r = sig / 100.0 if sig.max() > 1.5 else sig
        absorbance = -np.log10(np.clip(1.0 - r, 1e-6, 1.0))
    else:
        raise ValueError("signal_type must be transmittance, absorbance, or reflectance")

    peaks = detect_peaks(wl, smooth(absorbance), prominence=None)
    band_gap = tauc_band_gap(wl, absorbance, transition=transition) if compute_band_gap else None

    return {
        "signal_type": signal_type,
        "absorbance": absorbance.tolist(),
        "peaks": peaks,
        "peak_count": len(peaks),
        "lambda_max_nm": peaks[0]["x"] if peaks else None,
        "band_gap": band_gap,
        "summary": {
            "wavelength_min_nm": float(wl.min()),
            "wavelength_max_nm": float(wl.max()),
            "absorbance_max": float(absorbance.max()),
            "n_points": int(wl.size),
        },
    }


def analyze_peak_spectrum(
    x: Sequence[float],
    intensity: Sequence[float],
    kind: str,
    x_label: str,
) -> Dict[str, object]:
    """Shared analyzer for FTIR / Raman: baseline-correct then detect peaks.

    `kind` is 'ftir' or 'raman'; `x_label` is 'wavenumber_cm-1' / 'raman_shift_cm-1'.
    """
    xa = _as_float_array(x, x_label)
    ya = _as_float_array(intensity, "intensity")
    if xa.size != ya.size:
        raise ValueError(f"{x_label} and intensity must be the same length")

    baseline = estimate_baseline(ya)
    corrected = ya - baseline
    peaks = detect_peaks(xa, smooth(corrected), prominence=None)

    return {
        "kind": kind,
        "x_label": x_label,
        "baseline_corrected": corrected.tolist(),
        "peaks": peaks,
        "peak_count": len(peaks),
        "summary": {
            "x_min": float(xa.min()),
            "x_max": float(xa.max()),
            "intensity_max": float(ya.max()),
            "n_points": int(xa.size),
        },
    }


# Planck-constant × speed-of-light in eV·nm (E[eV] = HC_EV_NM / λ[nm]).
HC_EV_NM = 1239.841984


def analyze_pl(wavelength_nm: Sequence[float], intensity: Sequence[float]) -> Dict[str, object]:
    """Photoluminescence: baseline-correct + detect emission peaks, and convert
    each peak wavelength to an emission energy (E = hc/λ). The dominant (most
    intense) peak's energy approximates the emission / band-gap energy.
    """
    result = analyze_peak_spectrum(wavelength_nm, intensity, kind="pl", x_label="wavelength_nm")

    peaks = result["peaks"]
    for p in peaks:
        x_nm = p.get("x")
        p["energy_ev"] = (HC_EV_NM / x_nm) if (x_nm and x_nm > 0) else None

    dominant = max(peaks, key=lambda p: p.get("height", 0.0), default=None)
    result["dominant_peak_nm"] = dominant["x"] if dominant else None
    result["dominant_emission_energy_ev"] = (
        (HC_EV_NM / dominant["x"]) if (dominant and dominant.get("x", 0) > 0) else None
    )
    return result

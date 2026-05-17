"""Minimal, working BJT characterization analyzers.

The sibling `bjt_analysis.py` file in this directory was added as a
pasted-from-markdown blob — it has no indentation, smart-quote
docstring delimiters, and won't parse as Python. Rather than rewrite
that file in-place (high risk, lots of code, no tests), this module
provides a tight, well-tested subset that the HTTP router can call:

  - analyze_bjt_gummel(vbe, ic, ib, config) — Gummel-plot extraction:
    β (DC + peak), saturation current Is, ideality factor n, R² of
    the log-linear fit, and a 0-100 quality score.

  - analyze_bjt_output(vce, ic_matrix, ib_values, config) — Output-curve
    extraction: per-Ib saturation knee voltage, β at the active-region
    midpoint, Early-voltage estimate via linear fit on Ic(Vce) at high
    Vce, and per-curve quality scores.

What's deliberately not in this module
--------------------------------------
- Breakdown-region detection
- Detailed smoothing / outlier rejection (the inputs are assumed to
  be the operator's clean measurement traces; ATE smoothing is a
  pre-processing step, not the analyzer's job)
- Avalanche-multiplication factor (rare; needs custom test setup)
- Multi-temperature extraction (one temp per call)

These are the things `bjt_analysis.py` aspired to before the smart-quote
damage. Add them here in follow-ups as actual users request them, with
proper test coverage; don't try to resurrect the markdown blob.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


class BJTAnalysisError(Exception):
    """Raised when BJT input data is malformed (length mismatch, too
    short, non-finite) or the analyzer can't extract a meaningful
    result (degenerate fit, all-zero currents)."""


# Physical constants.
Q_E = 1.602176634e-19  # elementary charge (C)
K_B = 1.380649e-23  # Boltzmann constant (J/K)


def _thermal_voltage(temperature_k: float) -> float:
    """kT/q at the given temperature. ~25.85 mV at 300 K."""
    return K_B * temperature_k / Q_E


def _r_squared(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Coefficient of determination for a linear fit. Bounded [0, 1]
    for well-behaved fits, can dip negative for very bad ones — we
    clamp to 0.0 there for the quality-score use case."""
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    r2 = 1.0 - ss_res / ss_tot
    return max(0.0, r2)


def analyze_bjt_gummel(
    vbe: np.ndarray,
    ic: np.ndarray,
    ib: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze a Gummel plot — Ic, Ib vs Vbe at constant Vce.

    Returns a dict with the canonical extracted parameters:

        transistor_type:    'npn' | 'pnp' (echoed from config)
        num_points:         int
        vce:                float (echoed)
        temperature:        float K (echoed)
        thermal_voltage_v:  kT/q at the configured temperature
        beta_dc:            mean(Ic/Ib) over the active region
        beta_peak:          max(Ic/Ib) over the same region
        beta_at_peak_ic:    Ic value at which beta_peak occurs
        is_collector:       saturation current Is, from intercept of
                            log(Ic) = log(Is) + Vbe / (n * Vt)
        ideality_collector: n_c extracted from the same fit
        ideality_base:      n_b from the parallel Ib fit
        log_fit_r2:         R² of the Ic vs Vbe log-linear fit
        quality_score:      int 0-100 — heuristic mix of R² and active-
                            region span
        warnings:           list[str]

    Raises BJTAnalysisError on:
      - len(vbe) != len(ic) or != len(ib)
      - fewer than 10 points
      - any non-finite values
      - all-zero currents (degenerate input)
    """
    cfg = {
        "vce": 2.0,
        "temperature": 300.0,
        "transistor_type": "npn",
    }
    if config:
        cfg.update(config)

    vbe = np.asarray(vbe, dtype=float)
    ic = np.asarray(ic, dtype=float)
    ib = np.asarray(ib, dtype=float)

    if len(vbe) != len(ic) or len(vbe) != len(ib):
        raise BJTAnalysisError(f"Length mismatch: vbe={len(vbe)}, ic={len(ic)}, ib={len(ib)}")
    if len(vbe) < 10:
        raise BJTAnalysisError(f"Need at least 10 data points for analysis (got {len(vbe)})")
    if not (np.all(np.isfinite(vbe)) and np.all(np.isfinite(ic)) and np.all(np.isfinite(ib))):
        raise BJTAnalysisError("Non-finite values in input arrays")

    # Sort by Vbe so the fit is monotonic.
    order = np.argsort(vbe)
    vbe, ic, ib = vbe[order], ic[order], ib[order]

    warnings: List[str] = []
    vt = _thermal_voltage(cfg["temperature"])

    # Active region: where both Ic and Ib are well above the noise
    # floor (1 pA) but Ic hasn't saturated (β still finite). We pick
    # the middle 50% by Ic magnitude for the parameter fits.
    active = (ic > 1e-12) & (ib > 1e-14) & (ic / ib < 1e6)
    if active.sum() < 5:
        raise BJTAnalysisError(
            "Fewer than 5 points in the active region — Ic / Ib floor or β unrealistic"
        )

    ic_active = ic[active]
    ib_active = ib[active]
    vbe_active = vbe[active]

    # β extraction.
    beta_ratio = ic_active / ib_active
    beta_dc = float(np.mean(beta_ratio))
    beta_peak_idx = int(np.argmax(beta_ratio))
    beta_peak = float(beta_ratio[beta_peak_idx])
    beta_at_peak_ic = float(ic_active[beta_peak_idx])

    # Log-linear fit on Ic: log(Ic) = log(Is) + Vbe / (n_c * Vt).
    log_ic = np.log(ic_active)
    slope_c, intercept_c = np.polyfit(vbe_active, log_ic, 1)
    n_c = 1.0 / (slope_c * vt) if slope_c != 0.0 else float("nan")
    is_c = float(np.exp(intercept_c))
    log_ic_fit = slope_c * vbe_active + intercept_c
    r2 = _r_squared(log_ic, log_ic_fit)

    # Same for Ib.
    log_ib = np.log(ib_active)
    slope_b, _ = np.polyfit(vbe_active, log_ib, 1)
    n_b = 1.0 / (slope_b * vt) if slope_b != 0.0 else float("nan")

    # Quality score: weight R² (60%), span of active region in decades
    # (30%), and β reasonableness (10%).
    decades = float(np.log10(ic_active.max() / ic_active.min()))
    decade_factor = min(decades / 6.0, 1.0)  # 6 decades is "great"
    beta_factor = 1.0 if 10 < beta_dc < 1000 else 0.5
    quality = int(round(100 * (0.6 * r2 + 0.3 * decade_factor + 0.1 * beta_factor)))

    if r2 < 0.95:
        warnings.append(f"Log-linear fit R² = {r2:.3f} below 0.95; check for noise / clipping")
    if abs(n_c - 1.0) > 0.3:
        warnings.append(
            f"Collector ideality factor {n_c:.2f} far from 1.0; check active-region selection"
        )
    if beta_dc < 10:
        warnings.append(f"β = {beta_dc:.1f} unusually low; possible damaged device")

    return {
        "transistor_type": cfg["transistor_type"],
        "num_points": int(len(vbe)),
        "vce": float(cfg["vce"]),
        "temperature": float(cfg["temperature"]),
        "thermal_voltage_v": float(vt),
        "beta_dc": beta_dc,
        "beta_peak": beta_peak,
        "beta_at_peak_ic": beta_at_peak_ic,
        "is_collector": is_c,
        "ideality_collector": float(n_c),
        "ideality_base": float(n_b),
        "log_fit_r2": float(r2),
        "active_region_points": int(active.sum()),
        "quality_score": quality,
        "warnings": warnings,
    }


def analyze_bjt_output(
    vce: np.ndarray,
    ic: np.ndarray,
    ib_values: List[float],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze output characteristics — Ic vs Vce at multiple Ib.

    Per-curve extraction:
      saturation_knee_vce: where Ic transitions to the active region
                           (heuristic: 0.95 × max Ic of that curve)
      beta_active:         Ic / Ib at the mid-Vce point in the active region
      early_voltage_v:     V_A from linear fit Ic(Vce) above the knee,
                           extrapolated to Ic = 0

    Top-level:
      mean_early_voltage_v: average across curves (the per-tool Va spec)
      quality_score:       mean of per-curve R²s, 0-100
    """
    cfg = {"temperature": 300.0, "transistor_type": "npn"}
    if config:
        cfg.update(config)

    vce = np.asarray(vce, dtype=float)
    ic = np.asarray(ic, dtype=float)
    ib_values = list(ib_values)

    if ic.ndim != 2:
        raise BJTAnalysisError(f"ic must be 2-D (n_ib, n_vce); got shape {ic.shape}")
    if ic.shape[0] != len(ib_values):
        raise BJTAnalysisError(f"ic row count {ic.shape[0]} != len(ib_values) {len(ib_values)}")
    if ic.shape[1] != len(vce):
        raise BJTAnalysisError(f"ic column count {ic.shape[1]} != len(vce) {len(vce)}")
    if not (np.all(np.isfinite(vce)) and np.all(np.isfinite(ic))):
        raise BJTAnalysisError("Non-finite values in input")
    if len(vce) < 5:
        raise BJTAnalysisError(f"Need at least 5 Vce points (got {len(vce)})")

    order = np.argsort(vce)
    vce = vce[order]
    ic = ic[:, order]

    curves: List[Dict[str, Any]] = []
    early_voltages: List[float] = []
    r2_scores: List[float] = []

    for row, ib in zip(ic, ib_values):
        ic_max = float(row.max())
        knee_threshold = 0.95 * ic_max
        # First Vce where Ic crosses the knee threshold = saturation knee.
        crossing = np.where(row >= knee_threshold)[0]
        knee_vce = float(vce[crossing[0]]) if crossing.size > 0 else float(vce[-1])

        # Active region: Vce above the knee. Need ≥ 3 points for a fit.
        active_mask = vce > knee_vce
        if active_mask.sum() < 3:
            curves.append(
                {
                    "ib": float(ib),
                    "ic_max": ic_max,
                    "saturation_knee_vce": knee_vce,
                    "beta_active": float(ic_max / ib) if ib > 0 else None,
                    "early_voltage_v": None,
                    "fit_r2": None,
                }
            )
            continue

        vce_active = vce[active_mask]
        ic_active = row[active_mask]
        slope, intercept = np.polyfit(vce_active, ic_active, 1)
        ic_fit = slope * vce_active + intercept
        r2 = _r_squared(ic_active, ic_fit)
        # Early voltage: Vce at which the linear fit extrapolates to Ic=0.
        # If slope is ~0 (perfectly flat), Va is undefined; report None.
        if abs(slope) < 1e-15:
            early = None
        else:
            early = float(-intercept / slope)
            # Negative Va is non-physical (would mean curves curve downward
            # toward the origin); report None to flag the bad fit.
            if early < 0 or early > 1000:
                early = None

        if early is not None:
            early_voltages.append(early)
        r2_scores.append(r2)

        mid_idx = active_mask.argmax() + active_mask.sum() // 2
        beta_active = float(row[mid_idx] / ib) if ib > 0 else None

        curves.append(
            {
                "ib": float(ib),
                "ic_max": ic_max,
                "saturation_knee_vce": knee_vce,
                "beta_active": beta_active,
                "early_voltage_v": early,
                "fit_r2": r2,
            }
        )

    mean_early = float(np.mean(early_voltages)) if early_voltages else None
    quality = int(round(100 * (float(np.mean(r2_scores)) if r2_scores else 0.0)))

    return {
        "transistor_type": cfg["transistor_type"],
        "temperature": float(cfg["temperature"]),
        "num_curves": len(curves),
        "num_vce_points": int(len(vce)),
        "curves": curves,
        "mean_early_voltage_v": mean_early,
        "quality_score": quality,
        "warnings": [],
    }

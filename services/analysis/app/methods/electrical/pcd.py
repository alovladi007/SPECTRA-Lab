"""Photoconductance-decay (PCD) analysis — effective minority-carrier lifetime
from a transient photoconductance (or excess-carrier) decay.

Clean, textbook implementation (pure functions, no DB / framework). After a
light pulse, the excess carrier density decays as Δn(t) = Δn₀·exp(-t/τ_eff), so
the photoconductance signal (∝ Δn) decays with the same time constant. Taking
ln(signal) vs time, the slope of the decay is -1/τ_eff.

    τ_eff = -1 / slope[ ln(signal) vs t ]   (single-exponential tail fit)

Reports the effective lifetime in microseconds with the fit R² so callers can
judge how well a single exponential describes the decay.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def analyze_pcd(
    time_s: List[float],
    signal: List[float],
    fit_floor_fraction: float = 0.05,
) -> Dict[str, object]:
    """Effective minority-carrier lifetime from a photoconductance-decay transient.

    Args:
        time_s: time stamps (seconds).
        signal: photoconductance / excess-carrier signal (arbitrary units).
        fit_floor_fraction: only fit the decay while the (baseline-subtracted)
            signal is above this fraction of the peak — keeps the noise floor
            out of the log-linear fit.
    """
    t = np.asarray(time_s, dtype=float)
    s = np.asarray(signal, dtype=float)
    if t.size != s.size:
        raise ValueError("time_s and signal must have the same length")
    if t.size < 5:
        raise ValueError("need at least 5 points")

    # Sort by time and subtract the noise floor (smallest sample).
    order = np.argsort(t)
    t, s = t[order], s[order]
    baseline = float(np.min(s))
    s = s - baseline

    peak_idx = int(np.argmax(s))
    peak_val = float(s[peak_idx])
    if peak_val <= 0:
        raise ValueError("signal has no positive excursion above baseline")

    # Decay tail: from the peak onward, while above the noise floor.
    floor = fit_floor_fraction * peak_val
    decay_t = t[peak_idx:]
    decay_s = s[peak_idx:]
    mask = decay_s > floor
    tt = decay_t[mask]
    ss = decay_s[mask]
    if tt.size < 3:
        raise ValueError("not enough decay points above the noise floor to fit")

    # Log-linear fit: ln(signal) = ln(A) - t/τ.
    t0 = float(tt[0])
    ln_s = np.log(ss)
    slope, intercept = np.polyfit(tt - t0, ln_s, 1)
    if slope >= 0:
        raise ValueError("signal is not decaying (non-negative slope) — check the input")

    tau_s = -1.0 / float(slope)

    # Coefficient of determination of the log-linear fit.
    pred = slope * (tt - t0) + intercept
    ss_res = float(np.sum((ln_s - pred) ** 2))
    ss_tot = float(np.sum((ln_s - np.mean(ln_s)) ** 2))
    r_squared = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "effective_lifetime_us": tau_s * 1e6,
        "effective_lifetime_s": tau_s,
        "decay_rate_per_s": -float(slope),
        "r_squared": r_squared,
        "peak_time_s": float(t[peak_idx]),
        "fit_points": int(tt.size),
        "baseline_subtracted": baseline,
    }

"""EBIC (Electron-Beam-Induced Current) line-scan analysis — minority-carrier
diffusion length from the exponential decay of the EBIC signal away from a
junction.

Clean, textbook implementation (pure functions, no DB / framework). In an EBIC
line scan across a junction the collected current peaks at the depletion region
and falls off in the quasi-neutral bulk as

    I(x) = I₀ · exp(-x / L)

where L is the minority-carrier diffusion length. Fitting ln(I) vs distance on
the decaying side gives L = -1/slope — the key quantitative result of an EBIC
measurement (the full 2-D map is a visualization layer on top of this).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def analyze_ebic(
    distance_um: List[float],
    current: List[float],
    fit_floor_fraction: float = 0.05,
) -> Dict[str, object]:
    """Minority-carrier diffusion length from an EBIC line scan.

    Args:
        distance_um: position along the line scan (micrometres).
        current: EBIC current (arbitrary units).
        fit_floor_fraction: only fit while the signal is above this fraction of
            the peak — keeps the noise floor out of the log-linear fit.
    """
    x = np.asarray(distance_um, dtype=float)
    i = np.asarray(current, dtype=float)
    if x.size != i.size:
        raise ValueError("distance_um and current must have the same length")
    if x.size < 5:
        raise ValueError("need at least 5 points")

    order = np.argsort(x)
    x, i = x[order], i[order]
    baseline = float(np.min(i))
    i = i - baseline

    peak_idx = int(np.argmax(i))
    peak_val = float(i[peak_idx])
    if peak_val <= 0:
        raise ValueError("EBIC signal has no positive excursion above baseline")

    # Decay tail in the bulk: from the peak (junction) outward, above the floor.
    floor = fit_floor_fraction * peak_val
    decay_x = x[peak_idx:]
    decay_i = i[peak_idx:]
    mask = decay_i > floor
    xx = decay_x[mask]
    ii = decay_i[mask]
    if xx.size < 3:
        raise ValueError("not enough decay points above the noise floor to fit")

    x0 = float(xx[0])
    ln_i = np.log(ii)
    slope, intercept = np.polyfit(xx - x0, ln_i, 1)
    if slope >= 0:
        raise ValueError("EBIC signal is not decaying away from the junction — check the scan")

    diffusion_length_um = -1.0 / float(slope)

    pred = slope * (xx - x0) + intercept
    ss_res = float(np.sum((ln_i - pred) ** 2))
    ss_tot = float(np.sum((ln_i - np.mean(ln_i)) ** 2))
    r_squared = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "diffusion_length_um": diffusion_length_um,
        "junction_position_um": float(x[peak_idx]),
        "r_squared": r_squared,
        "fit_points": int(xx.size),
        "baseline_subtracted": baseline,
    }

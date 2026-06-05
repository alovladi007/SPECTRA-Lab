"""Surface-roughness analysis from a 1-D height/intensity profile (microscopy /
profilometry / AFM line scan).

Clean, textbook implementation (pure functions, no DB / framework). Given a
height profile z(x) sampled along a line, after removing the mean line:

    Ra = (1/N) Σ |zᵢ|                 arithmetic mean roughness
    Rq = sqrt( (1/N) Σ zᵢ² )          RMS roughness
    Rt = max(z) - min(z)              total peak-to-valley height
    Rz = mean(5 highest peaks) - mean(5 lowest valleys)   (ten-point height)

These are the ISO-4287 amplitude parameters that any microscopy/AFM/stylus
profile yields — the real, quantitative output behind a 2-D surface image.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def analyze_roughness(profile: List[float]) -> Dict[str, object]:
    """ISO-4287 amplitude roughness parameters from a 1-D height profile.

    `profile` is the height (or intensity) at each sample point, in whatever
    unit the caller supplies (nm, µm, a.u.); the parameters come back in that
    same unit.
    """
    z = np.asarray(profile, dtype=float)
    if z.size < 5:
        raise ValueError("need at least 5 profile points")

    # Remove the mean line (DC component) — roughness is about deviations.
    mean_height = float(np.mean(z))
    dev = z - mean_height

    ra = float(np.mean(np.abs(dev)))
    rq = float(np.sqrt(np.mean(dev**2)))
    rt = float(np.max(z) - np.min(z))

    # Ten-point height Rz: mean of the 5 highest peaks minus mean of the 5
    # lowest valleys (clamp the count for short profiles).
    k = min(5, z.size)
    highest = np.sort(dev)[-k:]
    lowest = np.sort(dev)[:k]
    rz = float(np.mean(highest) - np.mean(lowest))

    skew = float(np.mean(dev**3) / (rq**3)) if rq > 0 else 0.0  # Rsk
    kurt = float(np.mean(dev**4) / (rq**4)) if rq > 0 else 0.0  # Rku

    return {
        "ra": ra,
        "rq": rq,
        "rt_peak_to_valley": rt,
        "rz_ten_point": rz,
        "skewness_rsk": skew,
        "kurtosis_rku": kurt,
        "mean_height": mean_height,
        "n_points": int(z.size),
    }

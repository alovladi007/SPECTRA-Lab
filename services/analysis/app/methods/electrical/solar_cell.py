"""Solar-cell I-V analysis — Voc, Isc, fill factor, and power-conversion
efficiency from an illuminated current-voltage sweep.

Clean, textbook implementation (pure functions, no DB / framework). The repo's
older solar_cell_analysis.py is corrupted (markdown paste — won't import), so
this is a correct from-scratch replacement, validated against an ideal
single-diode curve in the unit tests.

Convention: the illuminated I-V is supplied in the photovoltaic "generating"
form — current is positive at V=0 (that's I_sc) and falls to zero at V = V_oc.
Power P = V·I is then positive in 0 ≤ V ≤ V_oc, and the maximum-power point
(V_mp, I_mp) lives in that window.

    Fill factor   FF = (V_mp · I_mp) / (V_oc · I_sc)
    Efficiency    η  = P_max / (irradiance · area)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

# AM1.5G one-sun reference irradiance: 100 mW/cm² = 0.1 W/cm².
AM15_IRRADIANCE_W_CM2 = 0.1


def _voc_from_curve(v: np.ndarray, i: np.ndarray) -> tuple[float, bool]:
    """Open-circuit voltage = V where I crosses zero (+ -> -).

    Returns (voc, measured). If the sweep never reaches I=0, returns the last
    voltage with measured=False (V_oc is then a lower bound, not interpolated).
    """
    for k in range(len(i) - 1):
        if i[k] >= 0 >= i[k + 1] and i[k] != i[k + 1]:
            # Linear interpolation of V at I = 0 between k and k+1.
            frac = i[k] / (i[k] - i[k + 1])
            return float(v[k] + frac * (v[k + 1] - v[k])), True
    return float(v[-1]), False


def analyze_solar_cell(
    voltage: List[float],
    current: List[float],
    cell_area_cm2: Optional[float] = None,
    irradiance_w_cm2: float = AM15_IRRADIANCE_W_CM2,
) -> Dict[str, object]:
    """Extract solar-cell figures of merit from an illuminated I-V sweep."""
    v = np.asarray(voltage, dtype=float)
    i = np.asarray(current, dtype=float)
    if v.size != i.size:
        raise ValueError("voltage and current must have the same length")
    if v.size < 5:
        raise ValueError("need at least 5 I-V points")

    # Sort by ascending voltage.
    order = np.argsort(v)
    v, i = v[order], i[order]

    isc = float(np.interp(0.0, v, i))  # current at V = 0
    voc, voc_measured = _voc_from_curve(v, i)

    # Maximum power point, restricted to the generating quadrant (V≥0, I≥0, V≤Voc).
    power = v * i
    gen = (v >= 0.0) & (v <= voc) & (i >= 0.0)
    if not np.any(gen):
        raise ValueError(
            "no power-generating region found — check the sign convention "
            "(expected I>0 at V=0, falling to 0 at V_oc)"
        )
    masked_power = np.where(gen, power, -np.inf)
    pidx = int(np.argmax(masked_power))
    p_max = float(power[pidx])
    v_mp = float(v[pidx])
    i_mp = float(i[pidx])

    fill_factor: Optional[float] = None
    if voc > 0 and isc > 0:
        fill_factor = p_max / (voc * isc)

    efficiency: Optional[float] = None
    if cell_area_cm2 and cell_area_cm2 > 0 and irradiance_w_cm2 > 0:
        p_in_w = irradiance_w_cm2 * cell_area_cm2  # incident power (W)
        efficiency = p_max / p_in_w

    return {
        "voc_v": voc,
        "voc_measured": voc_measured,
        "isc_a": isc,
        "v_mp_v": v_mp,
        "i_mp_a": i_mp,
        "p_max_w": p_max,
        "fill_factor": fill_factor,
        "fill_factor_percent": (fill_factor * 100.0) if fill_factor is not None else None,
        "efficiency": efficiency,
        "efficiency_percent": (efficiency * 100.0) if efficiency is not None else None,
        "irradiance_w_cm2": irradiance_w_cm2,
    }

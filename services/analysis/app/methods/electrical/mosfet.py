"""Minimal, working MOSFET characterization analyzers.

Mirrors the pattern of `bjt.py` (PR #37): a clean, testable subset
sitting next to the markdown-paste-damaged `mosfet_analysis.py` which
won't compile. The original is left alone (excluded from black via
pyproject.toml); the HTTP router imports from this module.

Two analyses:
  - analyze_mosfet_transfer(voltage_gate, current_drain, vds_fixed, ...)
    Transfer curve I_D vs V_GS at fixed V_DS. Extracts threshold
    voltage (Vth) via linear extrapolation of √I_D, transconductance
    (gm), subthreshold slope (mV/decade), on/off ratio, peak mobility
    (rough; assumes long-channel square-law in saturation), and a
    0-100 quality score.

  - analyze_mosfet_output(voltage_drain_array, current_drain,
    voltage_gate_array, ...)
    Output curves I_D vs V_DS at multiple V_GS. Extracts per-curve
    saturation knee, output conductance (g_ds), channel-length-
    modulation parameter (λ), and a per-curve quality score.

What's deliberately not in this module
--------------------------------------
- Detailed mobility extraction with effective-field correction
- DIBL (drain-induced barrier lowering) — needs measurements at
  multiple V_DS
- Body-effect (V_BS) sweeps
- Short-channel + velocity-saturation regime fits
- Hot-carrier / NBTI / PBTI degradation extraction

These are real-world extensions; the platform's "MOSFET Analysis"
dashboard doesn't drive them yet, so the analyzer doesn't model them.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


class MOSFETAnalysisError(Exception):
    """Raised when MOSFET input data is malformed (shape, length, non-
    finite) or the analyzer can't extract a meaningful result."""


def _r_squared(y: np.ndarray, y_hat: np.ndarray) -> float:
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return max(0.0, 1.0 - ss_res / ss_tot)


def analyze_mosfet_transfer(
    voltage_gate: np.ndarray,
    current_drain: np.ndarray,
    vds_fixed: float,
    device_type: str = "n-mos",
    width: float = 10e-6,
    length: float = 1e-6,
    oxide_thickness: float = 5e-9,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze a MOSFET transfer characteristic — I_D vs V_GS at fixed V_DS.

    Returns:
      device_type, vds_fixed, width, length, oxide_thickness  (echoed)
      num_points, threshold_voltage, transconductance_peak,
      subthreshold_slope_mvpd, on_off_ratio, mobility_peak,
      gm_at_peak_v, fit_r2, quality_score, warnings, transfer_data

    Method:
      Vth via linear extrapolation of √I_D = K(V_GS - Vth) in the
      strong-inversion region (top half of I_D range), gm = dI_D/dV_GS
      smoothed across that region, subthreshold slope = (dV_GS/d log10 I_D)
      in the weak-inversion region (currents 100x to 10000x the floor).
      μ_peak = gm_peak * L / (W * Cox * V_DS) where Cox = ε_ox / t_ox.

    Raises MOSFETAnalysisError on length mismatch, < 10 points, or
    non-finite input.
    """
    voltage_gate = np.asarray(voltage_gate, dtype=float)
    current_drain = np.asarray(current_drain, dtype=float)

    if len(voltage_gate) != len(current_drain):
        raise MOSFETAnalysisError(
            f"Length mismatch: voltage_gate={len(voltage_gate)}, "
            f"current_drain={len(current_drain)}"
        )
    if len(voltage_gate) < 10:
        raise MOSFETAnalysisError(f"Need at least 10 data points (got {len(voltage_gate)})")
    if not (np.all(np.isfinite(voltage_gate)) and np.all(np.isfinite(current_drain))):
        raise MOSFETAnalysisError("Non-finite values in input arrays")

    # For p-MOS, currents and voltages are negative; use absolute
    # values throughout so the same code path handles both. Sort by
    # the ABSOLUTE V_GS so the saturation-side (small |V_GS - V_th|)
    # comes first regardless of signed direction.
    is_pmos = device_type.lower() in ("p-mos", "pmos", "p")
    sign = -1.0 if is_pmos else 1.0
    vgs_abs = sign * voltage_gate
    id_abs = sign * current_drain
    order = np.argsort(vgs_abs)
    voltage_gate = voltage_gate[order]
    current_drain = current_drain[order]
    vgs_abs = vgs_abs[order]
    id_abs = id_abs[order]

    # Vth extraction via √I_D fit in the SATURATION region.
    #
    # In saturation, I_D = (1/2) k' (W/L) (V_GS - V_th)², so √I_D is
    # linear in V_GS with x-intercept = V_th. In the linear region,
    # I_D is linear in V_GS instead, and the same fit gives a wrong
    # answer (V_th + V_DS/2 in the simple model).
    #
    # We don't know the saturation/linear boundary a priori — it
    # depends on the unknown V_th. Heuristic: take the BOTTOM HALF of
    # the strong-inversion range (above noise floor, below the max).
    # The bottom half is close to threshold, where V_GS - V_th is
    # small, so V_DS > V_GS - V_th holds and the device is in
    # saturation regardless of the specific V_DS used.
    id_max = float(np.max(id_abs))
    strong_mask = id_abs > 0.05 * id_max  # 5% of max — well above noise
    if strong_mask.sum() < 5:
        raise MOSFETAnalysisError("Fewer than 5 points above the 5%-of-max strong-inversion floor")
    strong_vgs = vgs_abs[strong_mask]
    strong_id = id_abs[strong_mask]
    # Bottom half by V_GS — the saturation-dominated portion.
    half_n = max(3, strong_mask.sum() // 2)
    sat_vgs = strong_vgs[:half_n]
    sat_id = strong_id[:half_n]
    sqrt_id = np.sqrt(np.clip(sat_id, 0, None))
    slope_sqrt, intercept_sqrt = np.polyfit(sat_vgs, sqrt_id, 1)
    vth_abs = -intercept_sqrt / slope_sqrt if slope_sqrt != 0 else float("nan")
    threshold_voltage = sign * vth_abs

    # gm = d I_D / d V_GS for peak-gm + mobility extraction. Computed
    # on the full curve; peak in real-world data sits in the
    # saturation-linear transition area.
    gm = np.gradient(id_abs, vgs_abs)
    gm_peak_idx = int(np.argmax(gm))
    gm_peak = float(gm[gm_peak_idx])
    gm_at_v = float(voltage_gate[gm_peak_idx])

    # Subthreshold slope: in the weak-inversion region (currents 100x to
    # 10000x the noise floor), I_D vs V_GS in log space is linear.
    # SS = 1 / slope of log10(I_D) vs V_GS, in mV/decade.
    floor = max(1e-15, float(np.min(id_abs[id_abs > 0])) if (id_abs > 0).any() else 1e-15)
    weak_mask = (id_abs > 100 * floor) & (id_abs < 1e4 * floor)
    if weak_mask.sum() >= 3:
        log_id = np.log10(id_abs[weak_mask])
        slope_ss, _ = np.polyfit(vgs_abs[weak_mask], log_id, 1)
        subthreshold_slope_mvpd = (1000.0 / slope_ss) if slope_ss > 0 else float("nan")
    else:
        subthreshold_slope_mvpd = float("nan")

    # On/off ratio.
    id_min = max(floor, float(np.min(id_abs[id_abs > 0])) if (id_abs > 0).any() else floor)
    on_off_ratio = float(id_max / id_min)

    # Peak mobility from square-law in saturation:
    #   I_D = (1/2) * μ * Cox * (W/L) * (V_GS - Vth)^2 * (1 + λ V_DS)
    # → μ = gm * L / (W * Cox * V_DS) (rough; neglects λ).
    # Cox = ε_ox / t_ox, with ε_ox for SiO2 ≈ 3.9 * 8.854e-12 F/m.
    cox = (3.9 * 8.854e-12) / max(oxide_thickness, 1e-12)
    vds_for_mu = max(abs(vds_fixed), 0.01)
    mobility_peak = gm_peak * length / (width * cox * vds_for_mu)

    # Quality: R² of the √I_D linear fit + reasonableness of subthreshold slope.
    sqrt_id_fit = slope_sqrt * sat_vgs + intercept_sqrt
    fit_r2 = _r_squared(sqrt_id, sqrt_id_fit)
    ss_factor = 1.0
    if np.isfinite(subthreshold_slope_mvpd):
        # Ideal SS at 300 K = 60 mV/decade. Anything 60-200 is normal.
        ss_factor = 1.0 if 50 <= subthreshold_slope_mvpd <= 200 else 0.5
    quality_score = int(round(100 * (0.7 * fit_r2 + 0.3 * ss_factor)))

    warnings: List[str] = []
    if fit_r2 < 0.95:
        warnings.append(f"√I_D fit R²={fit_r2:.3f} below 0.95")
    if np.isfinite(subthreshold_slope_mvpd) and subthreshold_slope_mvpd < 60:
        warnings.append(
            f"Subthreshold slope {subthreshold_slope_mvpd:.0f} mV/dec "
            "below 60 — measurement-noise floor too tight or device too short?"
        )
    if on_off_ratio < 1e3:
        warnings.append(f"On/off ratio {on_off_ratio:.1e} unusually low")

    transfer_data = [
        {
            "vgs": float(vg),
            "id": float(idv),
            "log_id": (float(np.log10(abs(idv))) if abs(idv) > 0 else None),
        }
        for vg, idv in zip(voltage_gate, current_drain)
    ]

    return {
        "device_type": device_type,
        "vds_fixed": float(vds_fixed),
        "width": float(width),
        "length": float(length),
        "oxide_thickness": float(oxide_thickness),
        "num_points": int(len(voltage_gate)),
        "threshold_voltage": float(threshold_voltage),
        "transconductance_peak": float(gm_peak),
        "gm_at_peak_v": float(gm_at_v),
        "subthreshold_slope_mvpd": float(subthreshold_slope_mvpd),
        "on_off_ratio": float(on_off_ratio),
        "mobility_peak": float(mobility_peak),
        "fit_r2": float(fit_r2),
        "quality_score": quality_score,
        "warnings": warnings,
        "transfer_data": transfer_data,
    }


def analyze_mosfet_output(
    voltage_drain_array: np.ndarray,
    current_drain: np.ndarray,
    voltage_gate_array: List[float],
    device_type: str = "n-mos",
    width: float = 10e-6,
    length: float = 1e-6,
    oxide_thickness: float = 5e-9,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze MOSFET output characteristics — I_D vs V_DS at multiple V_GS.

    Returns per-curve extraction (saturation V_DS, channel-length
    modulation λ, output conductance g_ds) + a top-level mean λ and
    quality score across the family.

    `current_drain` is a 2-D array with shape (n_vgs, n_vds).
    """
    voltage_drain_array = np.asarray(voltage_drain_array, dtype=float)
    current_drain = np.asarray(current_drain, dtype=float)
    voltage_gate_array = list(voltage_gate_array)

    if current_drain.ndim != 2:
        raise MOSFETAnalysisError(
            f"current_drain must be 2-D (n_vgs, n_vds); got shape {current_drain.shape}"
        )
    if current_drain.shape[0] != len(voltage_gate_array):
        raise MOSFETAnalysisError(
            f"current_drain row count {current_drain.shape[0]} != len(voltage_gate_array) "
            f"{len(voltage_gate_array)}"
        )
    if current_drain.shape[1] != len(voltage_drain_array):
        raise MOSFETAnalysisError(
            f"current_drain col count {current_drain.shape[1]} != len(voltage_drain_array) "
            f"{len(voltage_drain_array)}"
        )
    if len(voltage_drain_array) < 5:
        raise MOSFETAnalysisError(f"Need at least 5 V_DS points (got {len(voltage_drain_array)})")

    is_pmos = device_type.lower() in ("p-mos", "pmos", "p")
    sign = -1.0 if is_pmos else 1.0
    vds = sign * voltage_drain_array
    id_2d = sign * current_drain

    order = np.argsort(vds)
    vds = vds[order]
    id_2d = id_2d[:, order]

    curves: List[Dict[str, Any]] = []
    lambdas: List[float] = []
    r2_scores: List[float] = []

    for row, vgs in zip(id_2d, voltage_gate_array):
        id_max = float(row.max())
        knee_threshold = 0.9 * id_max
        crossings = np.where(row >= knee_threshold)[0]
        knee_vds = float(vds[crossings[0]]) if crossings.size else float(vds[-1])

        active_mask = vds > knee_vds
        if active_mask.sum() < 3:
            curves.append(
                {
                    "vgs": float(vgs),
                    "id_max": id_max,
                    "saturation_vds": knee_vds,
                    "output_conductance": None,
                    "lambda": None,
                    "fit_r2": None,
                }
            )
            continue

        vds_act = vds[active_mask]
        id_act = row[active_mask]
        slope, intercept = np.polyfit(vds_act, id_act, 1)
        # I_D = I_sat * (1 + λ V_DS). Linear fit gives slope = I_sat * λ
        # and intercept = I_sat (extrapolated to V_DS=0 in active region).
        i_sat = float(intercept)
        lam = float(slope / i_sat) if i_sat != 0 else float("nan")
        g_ds = float(slope)
        if 0 < lam < 1:
            lambdas.append(lam)
        id_fit = slope * vds_act + intercept
        r2 = _r_squared(id_act, id_fit)
        r2_scores.append(r2)

        curves.append(
            {
                "vgs": float(vgs),
                "id_max": id_max,
                "saturation_vds": knee_vds,
                "output_conductance": g_ds,
                "lambda": lam if np.isfinite(lam) else None,
                "fit_r2": r2,
            }
        )

    mean_lambda = float(np.mean(lambdas)) if lambdas else None
    quality_score = int(round(100 * (float(np.mean(r2_scores)) if r2_scores else 0.0)))

    return {
        "device_type": device_type,
        "width": float(width),
        "length": float(length),
        "oxide_thickness": float(oxide_thickness),
        "num_curves": len(curves),
        "num_vds_points": int(len(vds)),
        "curves": curves,
        "mean_lambda": mean_lambda,
        "quality_score": quality_score,
        "warnings": [],
    }

"""Minimal C-V profiling analyzers — MOS capacitor + Schottky diode.

Sibling to bjt.py and mosfet.py: clean, testable subset replacing the
markdown-paste-damaged `cv_profiling.py` that won't compile.

Module name uses `_lite` suffix to avoid clashing with the existing
broken file's import path; the router imports from here.

Two analyses:

  analyze_mos_cv(voltage, capacitance, frequency, area, substrate_type)
    A MOS C-V trace has three regions: accumulation (high C, C ≈ Cox),
    depletion (decreasing C as depletion widens), and inversion (low C
    in high-frequency CV; high again in low-frequency CV). The
    transition from accumulation to depletion → flat-band voltage.
    Threshold voltage from the strong-inversion edge.

  analyze_schottky_cv(voltage, capacitance, area, substrate_type)
    Schottky junctions follow 1/C² ∝ (V_bi - V) in reverse bias.
    Linear fit of 1/C² vs V → built-in voltage V_bi from the x-intercept
    + doping concentration N_D from the slope.

What's deliberately not in this module
--------------------------------------
- Detailed interface-trap density (Dit) extraction (needs hi-lo or
  conductance method; multi-frequency sweeps)
- Series resistance correction
- Mercury-probe C-V geometry / edge-effect correction
- Hysteresis analysis from forward+reverse sweeps
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

# Physical constants.
EPS_0 = 8.854e-12  # F/m (permittivity of free space)
EPS_SI = 11.7 * EPS_0  # F/m (silicon)
EPS_OX = 3.9 * EPS_0  # F/m (SiO2)
Q_E = 1.602176634e-19  # C
K_B = 1.380649e-23  # J/K


class CVAnalysisError(Exception):
    """Raised when C-V input is malformed or extraction can't converge."""


def _r_squared(y: np.ndarray, y_hat: np.ndarray) -> float:
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return max(0.0, 1.0 - ss_res / ss_tot)


def analyze_mos_cv(
    voltage: np.ndarray,
    capacitance: np.ndarray,
    frequency: float = 1e6,
    area: float = 1e-4,
    substrate_type: str = "p-type",
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze a MOS-capacitor C-V trace.

    Returns:
      oxide_capacitance        Cox (F/cm²) — average of top 5% of |C|
      oxide_thickness          t_ox = ε_ox / Cox  (m)
      flatband_voltage         V_fb — V_GS where C = ~95% Cox
                               (entering accumulation)
      threshold_voltage        V_th — V_GS where dC/dV is steepest
                               on the inversion side (rough estimator)
      substrate_doping         N_sub from depletion approximation at
                               the minimum-C point
      cmin, cmax, cmin_v       extrema for visual reference
      quality_score, warnings, cv_data
    """
    voltage = np.asarray(voltage, dtype=float)
    capacitance = np.asarray(capacitance, dtype=float)

    if len(voltage) != len(capacitance):
        raise CVAnalysisError(
            f"Length mismatch: voltage={len(voltage)}, capacitance={len(capacitance)}"
        )
    if len(voltage) < 10:
        raise CVAnalysisError(f"Need at least 10 data points (got {len(voltage)})")
    if not (np.all(np.isfinite(voltage)) and np.all(np.isfinite(capacitance))):
        raise CVAnalysisError("Non-finite values in input arrays")

    order = np.argsort(voltage)
    voltage, capacitance = voltage[order], capacitance[order]
    c_abs = np.abs(capacitance)

    # Cox: average top 5% of |C| samples (the accumulation plateau).
    n_top = max(3, len(c_abs) // 20)
    cox_far = float(np.mean(np.sort(c_abs)[-n_top:]))  # in farads, not per-area
    # Convert to F/cm² by dividing by area (cm²).
    area_cm2 = max(area, 1e-12)
    cox_per_area = cox_far / area_cm2
    # ε_ox / Cox (per-area) = t_ox in meters. Cox per cm² → per m²: *1e4.
    cox_per_m2 = cox_per_area * 1e4
    oxide_thickness = EPS_OX / max(cox_per_m2, 1e-30)

    # V_fb: voltage at which C falls to 95% of Cox (transitioning out
    # of accumulation toward depletion).
    threshold_c = 0.95 * cox_far
    is_pmos = substrate_type.lower().startswith("p")
    # For p-type substrate, accumulation is at NEGATIVE V_GS — sweep
    # from high V (inversion) to low V (accumulation). Find V where
    # C crosses 95% Cox going the right direction.
    if is_pmos:
        # Accumulation at negative V → find first index from the LEFT
        # where C >= 0.95 Cox.
        idx_fb = np.argmax(c_abs >= threshold_c)
    else:
        # n-type: accumulation at positive V → find LAST index where
        # C >= 0.95 Cox.
        idx_fb_array = np.where(c_abs >= threshold_c)[0]
        idx_fb = int(idx_fb_array[-1]) if idx_fb_array.size else int(len(c_abs) - 1)
    flatband_voltage = float(voltage[idx_fb])

    # V_th from steepest dC/dV (depletion-to-inversion transition).
    dc_dv = np.gradient(c_abs, voltage)
    # For p-substrate, dC/dV is most NEGATIVE at the depletion knee
    # (capacitance falling as V_GS rises into depletion). For n-substrate
    # it's most POSITIVE. Take the extremum that matches.
    if is_pmos:
        idx_th = int(np.argmin(dc_dv))
    else:
        idx_th = int(np.argmax(dc_dv))
    threshold_voltage = float(voltage[idx_th])

    # Substrate doping from the depletion approximation at C_min.
    c_min = float(np.min(c_abs))
    c_min_v = float(voltage[int(np.argmin(c_abs))])
    # In strong inversion (high freq), C_min ≈ ε_si / W_max where
    # W_max = sqrt(4 * ε_si * φ_F / (q * N_sub)). For a rough estimate:
    #   N_sub ≈ ε_si * (1/C_min - 1/Cox)^{-1} * 4 * V_T / q (skipping φ_F)
    # Simpler: use C_min and C_max relation:
    #   (1/C_min - 1/Cox) = W_max / ε_si → N_sub from W_max.
    one_over_diff = (1.0 / c_min) - (1.0 / cox_far)
    if one_over_diff > 0:
        w_max = one_over_diff * EPS_SI * area_cm2 * 1e-4  # in meters
        # Order-of-magnitude only; φ_F estimated as 0.4 V for typical Si.
        phi_f = 0.4
        substrate_doping = (4.0 * EPS_SI * phi_f) / (Q_E * max(w_max, 1e-12) ** 2)
    else:
        substrate_doping = float("nan")

    fit_r2 = 1.0  # No fit here; C_min/C_max extrema are exact reads.
    quality_score = 75  # Heuristic: solid for clean traces; bumps via warnings.

    warnings: List[str] = []
    if cox_far <= 0:
        warnings.append("Cox extracted as zero — check capacitance signs")
    if oxide_thickness <= 0 or oxide_thickness > 1e-6:
        warnings.append(f"t_ox = {oxide_thickness * 1e9:.1f} nm outside the 1-1000 nm range")

    cv_data = [
        {
            "voltage": float(v),
            "capacitance": float(c),
            "inv_c_squared": float(1.0 / (c * c)) if abs(c) > 0 else None,
        }
        for v, c in zip(voltage, capacitance)
    ]

    return {
        "frequency": float(frequency),
        "area": float(area),
        "substrate_type": substrate_type,
        "num_points": int(len(voltage)),
        "oxide_capacitance": float(cox_per_area),
        "oxide_thickness": float(oxide_thickness),
        "flatband_voltage": flatband_voltage,
        "threshold_voltage": threshold_voltage,
        "cmin": c_min,
        "cmax": float(np.max(c_abs)),
        "cmin_v": c_min_v,
        "substrate_doping": float(substrate_doping) if np.isfinite(substrate_doping) else None,
        "fit_r2": fit_r2,
        "quality_score": quality_score,
        "warnings": warnings,
        "cv_data": cv_data,
    }


def analyze_schottky_cv(
    voltage: np.ndarray,
    capacitance: np.ndarray,
    frequency: float = 1e6,
    area: float = 1e-4,
    substrate_type: str = "n-type",
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze a Schottky-diode C-V trace.

    Linear fit of 1/C² vs V in the reverse-bias region:
      1/C² = (2 / (q * ε_si * N_D * A²)) * (V_bi - V)
    yields:
      slope     → N_D (doping concentration)
      x-int     → V_bi (built-in voltage)
      barrier_height ≈ V_bi + (kT/q) ln(N_c / N_D) — we report just V_bi
                   plus a simple Schottky-Mott barrier estimate.

    Returns extracted parameters + the linearized 1/C² data.
    """
    voltage = np.asarray(voltage, dtype=float)
    capacitance = np.asarray(capacitance, dtype=float)

    if len(voltage) != len(capacitance):
        raise CVAnalysisError(
            f"Length mismatch: voltage={len(voltage)}, capacitance={len(capacitance)}"
        )
    if len(voltage) < 10:
        raise CVAnalysisError(f"Need at least 10 data points (got {len(voltage)})")
    if not (np.all(np.isfinite(voltage)) and np.all(np.isfinite(capacitance))):
        raise CVAnalysisError("Non-finite values in input arrays")
    if np.any(capacitance == 0):
        raise CVAnalysisError("Zero capacitance values — can't compute 1/C²")

    order = np.argsort(voltage)
    voltage, capacitance = voltage[order], capacitance[order]
    inv_c_sq = 1.0 / (capacitance**2)
    area_cm2 = max(area, 1e-12)
    area_m2 = area_cm2 * 1e-4

    # Pick the reverse-bias (linear) region: top 60% of the V range
    # by sorted V, where 1/C² is monotonically rising.
    n = len(voltage)
    start = n // 5
    end = 4 * n // 5
    v_fit = voltage[start:end]
    inv_c_fit = inv_c_sq[start:end]
    slope, intercept = np.polyfit(v_fit, inv_c_fit, 1)
    inv_c_pred = slope * v_fit + intercept
    fit_r2 = _r_squared(inv_c_fit, inv_c_pred)

    # V_bi from x-intercept: 1/C² = 0 → V = -intercept/slope.
    builtin_voltage = float(-intercept / slope) if slope != 0 else float("nan")

    # N_D from slope: |slope| = 2 / (q ε_si N_D A²) → N_D = 2 / (q ε_si A² |slope|)
    if slope != 0:
        doping_concentration = 2.0 / (Q_E * EPS_SI * (area_m2**2) * abs(slope))
    else:
        doping_concentration = float("nan")

    # Schottky-Mott barrier estimate.
    # φ_B ≈ V_bi + (kT/q) * ln(N_C / N_D), N_C ≈ 2.8e25 m⁻³ for Si at 300 K.
    n_c = 2.8e25
    vt_300 = K_B * 300 / Q_E
    if np.isfinite(doping_concentration) and doping_concentration > 0:
        barrier_height = builtin_voltage + vt_300 * np.log(n_c / max(doping_concentration, 1.0))
    else:
        barrier_height = float("nan")

    quality_score = int(round(100 * fit_r2))
    warnings: List[str] = []
    if fit_r2 < 0.95:
        warnings.append(f"1/C² linear-fit R² = {fit_r2:.3f} below 0.95")
    if not np.isfinite(builtin_voltage) or builtin_voltage <= 0 or builtin_voltage > 5:
        warnings.append(f"V_bi = {builtin_voltage} outside typical 0-2 V Schottky range")

    cv_data = [
        {
            "voltage": float(v),
            "capacitance": float(c),
            "inv_c_squared": float(1.0 / (c * c)),
        }
        for v, c in zip(voltage, capacitance)
    ]

    return {
        "frequency": float(frequency),
        "area": float(area),
        "substrate_type": substrate_type,
        "num_points": int(len(voltage)),
        "builtin_voltage": float(builtin_voltage),
        "barrier_height": float(barrier_height) if np.isfinite(barrier_height) else None,
        "doping_concentration": (
            float(doping_concentration) if np.isfinite(doping_concentration) else None
        ),
        "fit_r2": float(fit_r2),
        "quality_score": quality_score,
        "warnings": warnings,
        "cv_data": cv_data,
    }

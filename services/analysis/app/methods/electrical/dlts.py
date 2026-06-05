"""DLTS (Deep-Level Transient Spectroscopy) — trap activation energy and
capture cross-section from an Arrhenius analysis of thermal emission rates.

Clean, textbook implementation (pure functions, no DB / framework). The repo's
older dlts_analysis.py is corrupted (markdown paste — won't import); this is a
correct from-scratch replacement, validated against synthetic data in tests.

A DLTS rate-window scan gives a set of (temperature T, thermal emission rate
e_n) points. The emission rate follows

    e_n = γ · σ · T² · exp(-E_a / (k_B T))

so the standard Arrhenius plot of ln(e_n / T²) vs 1/T is a straight line whose
slope is -E_a/k_B and whose intercept is ln(γ·σ):

    E_a = -slope · k_B            (trap activation energy, eV)
    σ   = exp(intercept) / γ      (capture cross-section, cm²)

γ is a material/carrier constant (≈ 3.25e21 cm⁻²·s⁻¹·K⁻² for electrons in Si);
it's a parameter here so the result is honest about that assumption.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

# Boltzmann constant in eV/K.
K_B_EV = 8.617333262e-5

# Default Arrhenius prefactor γ (cm⁻²·s⁻¹·K⁻²): electrons in silicon, order of
# magnitude. Carrier/material dependent — override per material.
GAMMA_SI_ELECTRONS = 3.25e21


def analyze_dlts(
    temperatures_k: List[float],
    emission_rates_per_s: List[float],
    gamma_cm2_s_k2: float = GAMMA_SI_ELECTRONS,
) -> Dict[str, object]:
    """Trap activation energy + capture cross-section from (T, e_n) DLTS points."""
    t = np.asarray(temperatures_k, dtype=float)
    e = np.asarray(emission_rates_per_s, dtype=float)
    if t.size != e.size:
        raise ValueError("temperatures_k and emission_rates_per_s must have the same length")
    if t.size < 3:
        raise ValueError("need at least 3 (T, emission-rate) points for an Arrhenius fit")
    if np.any(t <= 0):
        raise ValueError("temperatures must be positive (Kelvin)")
    if np.any(e <= 0):
        raise ValueError("emission rates must be positive")

    # Arrhenius coordinates: x = 1/T, y = ln(e_n / T²).
    x = 1.0 / t
    y = np.log(e / (t**2))

    slope, intercept = np.polyfit(x, y, 1)
    if slope >= 0:
        raise ValueError(
            "non-negative Arrhenius slope — emission rate should fall as 1/T rises; "
            "check the data"
        )

    e_a_ev = -float(slope) * K_B_EV
    cross_section_cm2 = float(np.exp(intercept)) / gamma_cm2_s_k2

    # R² of the linear Arrhenius fit.
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "trap_energy_ev": e_a_ev,
        "capture_cross_section_cm2": cross_section_cm2,
        "arrhenius_slope": float(slope),
        "arrhenius_intercept": float(intercept),
        "r_squared": r_squared,
        "gamma_cm2_s_k2": gamma_cm2_s_k2,
        "n_points": int(t.size),
    }

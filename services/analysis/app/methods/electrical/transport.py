"""Electrical transport analysis — four-point-probe sheet resistance and the
Hall effect (carrier type / concentration / mobility).

Clean, textbook implementations (pure functions, no DB / framework). The repo's
older hall_effect.py / four_point_probe.py modules are corrupted (markdown
artifacts from a doc paste — `__name__`→`**name**`, smart quotes, lost
indentation — they don't even import), so this is a correct from-scratch
replacement, validated against known values in the unit tests.

Conventions
-----------
- Four-point collinear probe on a thin sheet (probe spacing ≪ sample size):
      R_s = (π / ln 2) · (V / I)        [Ω/sq]   (the 4.5324 geometric factor)
      ρ   = R_s · t                      [Ω·cm]   when a thickness is given
- Hall effect (Hall-bar / van der Pauw single field):
      R_H = V_H · t / (I · B)            [cm³/C]  (sign gives carrier type)
      n   = 1 / (|R_H| · q)              [cm⁻³]
      μ_H = |R_H| / ρ                    [cm²/(V·s)]
"""

from __future__ import annotations

import math
from typing import Dict, Optional

# Elementary charge (C).
Q_ELEM = 1.602176634e-19

# Collinear four-point-probe geometric factor for a thin sheet: π / ln(2).
FPP_THIN_SHEET_FACTOR = math.pi / math.log(2.0)  # ≈ 4.5324


def four_point_probe(
    voltage_v: float,
    current_a: float,
    thickness_cm: Optional[float] = None,
) -> Dict[str, object]:
    """Sheet resistance (and resistivity, if a thickness is given) from a
    collinear four-point-probe measurement on a thin sheet."""
    if current_a == 0:
        raise ValueError("current_a must be non-zero")
    if voltage_v < 0 or current_a < 0:
        # Magnitudes only — sign carries no physical meaning for R_s here.
        voltage_v, current_a = abs(voltage_v), abs(current_a)

    sheet_resistance = FPP_THIN_SHEET_FACTOR * (voltage_v / current_a)  # Ω/sq

    resistivity_ohm_cm: Optional[float] = None
    if thickness_cm is not None:
        if thickness_cm <= 0:
            raise ValueError("thickness_cm must be positive")
        resistivity_ohm_cm = sheet_resistance * thickness_cm  # Ω·cm

    return {
        "sheet_resistance_ohm_sq": sheet_resistance,
        "resistivity_ohm_cm": resistivity_ohm_cm,
        "conductivity_s_cm": (1.0 / resistivity_ohm_cm) if resistivity_ohm_cm else None,
        "geometric_factor": FPP_THIN_SHEET_FACTOR,
        "method": "collinear four-point probe (thin sheet)",
    }


def hall_effect(
    hall_voltage_v: float,
    current_a: float,
    magnetic_field_t: float,
    thickness_cm: float,
    resistivity_ohm_cm: Optional[float] = None,
    sheet_resistance_ohm_sq: Optional[float] = None,
) -> Dict[str, object]:
    """Hall coefficient, carrier type, carrier concentration and Hall mobility.

    Provide resistivity OR sheet resistance to get mobility (ρ = R_s · t).
    """
    if current_a == 0 or magnetic_field_t == 0:
        raise ValueError("current_a and magnetic_field_t must be non-zero")
    if thickness_cm <= 0:
        raise ValueError("thickness_cm must be positive")

    # Work in SI for the physics, report in common units.
    t_m = thickness_cm * 1e-2
    r_h_si = (hall_voltage_v * t_m) / (current_a * magnetic_field_t)  # m³/C
    r_h_cm3 = r_h_si * 1e6  # cm³/C

    carrier_type = "n-type (electrons)" if r_h_si < 0 else "p-type (holes)"

    # |R_H| = 1 / (n q)  ->  n in m⁻³, convert to cm⁻³.
    n_m3 = 1.0 / (abs(r_h_si) * Q_ELEM)
    n_cm3 = n_m3 * 1e-6

    # Resolve resistivity (Ω·m) for mobility.
    rho_ohm_m: Optional[float] = None
    if resistivity_ohm_cm is not None and resistivity_ohm_cm > 0:
        rho_ohm_m = resistivity_ohm_cm * 1e-2
    elif sheet_resistance_ohm_sq is not None and sheet_resistance_ohm_sq > 0:
        rho_ohm_m = sheet_resistance_ohm_sq * t_m  # ρ = R_s · t

    mobility_cm2_vs: Optional[float] = None
    if rho_ohm_m:
        mu_si = abs(r_h_si) / rho_ohm_m  # m²/(V·s)
        mobility_cm2_vs = mu_si * 1e4  # cm²/(V·s)

    # Sheet carrier density n_s = I·B / (q·|V_H|)  [cm⁻²].
    sheet_carrier_cm2 = (current_a * magnetic_field_t) / (Q_ELEM * abs(hall_voltage_v)) * 1e-4

    return {
        "hall_coefficient_cm3_C": r_h_cm3,
        "carrier_type": carrier_type,
        "carrier_concentration_cm3": n_cm3,
        "sheet_carrier_density_cm2": sheet_carrier_cm2,
        "hall_mobility_cm2_Vs": mobility_cm2_vs,
        "resistivity_ohm_cm": (rho_ohm_m * 1e2) if rho_ohm_m else None,
    }

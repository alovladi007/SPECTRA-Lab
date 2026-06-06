"""Spectroscopic ellipsometry — pseudo-dielectric function (and pseudo n, k) from
the measured ellipsometric angles Ψ and Δ.

Clean, textbook implementation (pure functions, no DB / framework). Ellipsometry
measures the complex reflectance ratio

    ρ = r_p / r_s = tan(Ψ) · exp(iΔ)

For a semi-infinite (bulk) sample measured at angle of incidence φ in air, the
*pseudo-dielectric function* follows from the exact two-phase inversion

    ⟨ε⟩ = sin²(φ) · [ 1 + tan²(φ) · ((1 - ρ)/(1 + ρ))² ]

and the pseudo optical constants are n = √((|ε| + ε₁)/2), k = √((|ε| − ε₁)/2).
This is the standard point-by-point inversion — exact for a bulk sample and the
right zeroth-order readout for any sample (no model fitting required). Full
n/k/thickness layer-model regression is a heavier follow-up; this gives the real,
quantitative ⟨ε⟩(λ) / ⟨n⟩(λ) / ⟨k⟩(λ) that every ellipsometer reports first.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np


def analyze_ellipsometry(
    psi_deg: Sequence[float],
    delta_deg: Sequence[float],
    angle_of_incidence_deg: float,
    wavelength_nm: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Pseudo-dielectric function + pseudo n,k from (Ψ, Δ) at one incidence angle.

    Ψ and Δ are parallel arrays (spectroscopic scan); `angle_of_incidence_deg` is
    the single angle of incidence. `wavelength_nm` is optional (for the returned
    axis only).
    """
    psi = np.asarray(psi_deg, dtype=float)
    delta = np.asarray(delta_deg, dtype=float)
    if psi.size != delta.size:
        raise ValueError("psi_deg and delta_deg must have the same length")
    if psi.size < 1:
        raise ValueError("need at least one (psi, delta) point")
    if not (0.0 < angle_of_incidence_deg < 90.0):
        raise ValueError("angle_of_incidence_deg must be between 0 and 90")
    if np.any((psi <= 0.0) | (psi >= 90.0)):
        raise ValueError("psi must be in (0, 90) degrees")

    phi = math.radians(angle_of_incidence_deg)
    sin2 = math.sin(phi) ** 2
    tan2 = math.tan(phi) ** 2

    rho = np.tan(np.radians(psi)) * np.exp(1j * np.radians(delta))
    bracket = ((1.0 - rho) / (1.0 + rho)) ** 2
    eps = sin2 * (1.0 + tan2 * bracket)  # complex pseudo-dielectric function

    eps1 = np.real(eps)
    eps2 = np.imag(eps)
    mag = np.abs(eps)
    n = np.sqrt(np.maximum((mag + eps1) / 2.0, 0.0))
    k = np.sqrt(np.maximum((mag - eps1) / 2.0, 0.0))

    # Representative values at the first sample (or the only one).
    return {
        "angle_of_incidence_deg": angle_of_incidence_deg,
        "wavelength_nm": list(wavelength_nm) if wavelength_nm is not None else None,
        "eps1": eps1.tolist(),
        "eps2": eps2.tolist(),
        "n": n.tolist(),
        "k": k.tolist(),
        "n_points": int(psi.size),
        "summary": {
            "eps1_mean": float(np.mean(eps1)),
            "eps2_mean": float(np.mean(eps2)),
            "n_mean": float(np.mean(n)),
            "k_mean": float(np.mean(k)),
        },
    }


def fresnel_psi_delta(n: float, k: float, angle_of_incidence_deg: float) -> tuple[float, float]:
    """(Ψ, Δ) in degrees for a bulk sample of index N=n+ik in air — the forward
    model, used to generate physically-consistent test data."""
    phi = math.radians(angle_of_incidence_deg)
    big_n = complex(n, k)
    cos_i = math.cos(phi)
    sin_t = math.sin(phi) / big_n
    cos_t = np.sqrt(1.0 - sin_t**2)
    r_s = (cos_i - big_n * cos_t) / (cos_i + big_n * cos_t)
    r_p = (big_n * cos_i - cos_t) / (big_n * cos_i + cos_t)
    rho = r_p / r_s
    psi = math.degrees(math.atan(abs(rho)))
    delta = math.degrees(np.angle(rho) % (2 * math.pi))
    return psi, delta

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


# ============================================================================
# Multilayer film-stack model + n/k/thickness regression (Phase 6.5)
# ============================================================================
#
# Forward model: the standard recursive Fresnel (Airy) formulation for an
# ambient / layer_1 / … / layer_M / substrate stack. Reflection is rolled up
# from the substrate: for each layer j with complex index N_j and thickness
# d_j, the phase thickness is β_j = 2π·d_j·N_j·cosθ_j/λ and
#
#     r = (r_top + r_below·e^{2iβ}) / (1 + r_top·r_below·e^{2iβ})
#
# per polarization, with Snell's law N_0 sinθ_0 = N_j sinθ_j propagating the
# angle. ρ = r_p/r_s gives Ψ, Δ. Sign convention: N = n + ik with e^{+2iβ}
# phase (absorbing films decay correctly), matching fresnel_psi_delta and
# analyze_ellipsometry above so /analyze and /fit agree on the same data.
#
# Dispersion: each fitted layer uses a Cauchy index n(λ) = A + B/λ_µm² with a
# constant extinction k (adequate for the transparent/weakly-absorbing films
# ellipsometry thickness-fitting is used for). The substrate's optical
# constants must be SUPPLIED (constant n,k or per-wavelength arrays): we ship
# no built-in material tables, because approximate literature values baked in
# silently would corrupt every fit that relied on them.


def _snell_cos(big_n: np.ndarray, n0_sin_phi: complex) -> np.ndarray:
    """cosθ inside a medium of (array) index N given N₀·sinθ₀."""
    sin_t = n0_sin_phi / big_n
    return np.sqrt(1.0 - sin_t**2)


def _interface_r(n_i, cos_i, n_j, cos_j) -> tuple[np.ndarray, np.ndarray]:
    """Fresnel reflection coefficients (r_s, r_p) for interface i→j."""
    r_s = (n_i * cos_i - n_j * cos_j) / (n_i * cos_i + n_j * cos_j)
    r_p = (n_j * cos_i - n_i * cos_j) / (n_j * cos_i + n_i * cos_j)
    return r_s, r_p


def stack_psi_delta(
    wavelength_nm: Sequence[float],
    angle_of_incidence_deg: float,
    layers: Sequence[tuple[np.ndarray, float]],
    substrate_n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(Ψ, Δ) in degrees for an air / layers / substrate stack.

    ``layers`` is ordered top (ambient side) → bottom: each entry is
    (complex index array over wavelength, thickness_nm). ``substrate_n`` is
    the substrate's complex index array.
    """
    r_s, r_p = stack_amplitudes(wavelength_nm, angle_of_incidence_deg, layers, substrate_n)
    rho = r_p / r_s
    psi = np.degrees(np.arctan(np.abs(rho)))
    delta = np.degrees(np.angle(rho)) % 360.0
    return psi, delta


def stack_amplitudes(
    wavelength_nm: Sequence[float],
    angle_of_incidence_deg: float,
    layers: Sequence[tuple[np.ndarray, float]],
    substrate_n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Complex s and p reflection amplitudes for a coherent planar film stack."""
    lam = np.asarray(wavelength_nm, dtype=float)
    phi = math.radians(angle_of_incidence_deg)
    n0_sin = math.sin(phi)  # ambient N=1
    cos0 = math.cos(phi)

    # Indices/cosines per medium, ambient → substrate.
    media = [(np.ones_like(lam, dtype=complex), None)] + [
        (np.asarray(big_n, dtype=complex), d) for big_n, d in layers
    ]
    sub_n = np.asarray(substrate_n, dtype=complex)
    cosines = [np.full_like(lam, cos0, dtype=complex)] + [
        _snell_cos(big_n, n0_sin) for big_n, _ in media[1:]
    ]
    cos_sub = _snell_cos(sub_n, n0_sin)

    # Roll up from the deepest interface (last layer / substrate).
    bot_n, _ = media[-1]
    r_s, r_p = _interface_r(bot_n, cosines[-1], sub_n, cos_sub)
    for j in range(len(media) - 1, 0, -1):
        big_n, d = media[j]
        beta = 2.0 * math.pi * d * big_n * cosines[j] / lam
        phase = np.exp(2j * beta)
        top_n = media[j - 1][0]
        r_s_top, r_p_top = _interface_r(top_n, cosines[j - 1], big_n, cosines[j])
        r_s = (r_s_top + r_s * phase) / (1.0 + r_s_top * r_s * phase)
        r_p = (r_p_top + r_p * phase) / (1.0 + r_p_top * r_p * phase)

    return r_s, r_p


def _cauchy_n(lam_nm: np.ndarray, a: float, b_um2: float, k: float) -> np.ndarray:
    lam_um = lam_nm / 1000.0
    return (a + b_um2 / lam_um**2) + 1j * k


def _substrate_index(substrate: Dict[str, object], lam: np.ndarray) -> np.ndarray:
    """Complex substrate index from {'n': …, 'k': …} — scalars or per-λ arrays."""
    n_val = substrate.get("n")
    k_val = substrate.get("k", 0.0)
    if n_val is None:
        raise ValueError("substrate must provide 'n' (constant or per-wavelength array)")
    n_arr = np.full_like(lam, float(n_val)) if np.isscalar(n_val) else np.asarray(n_val, float)
    k_arr = np.full_like(lam, float(k_val)) if np.isscalar(k_val) else np.asarray(k_val, float)
    if n_arr.size != lam.size or k_arr.size != lam.size:
        raise ValueError("substrate n/k arrays must match the wavelength axis length")
    return n_arr + 1j * k_arr


def fit_multilayer(
    psi_deg: Sequence[float],
    delta_deg: Sequence[float],
    wavelength_nm: Sequence[float],
    angle_of_incidence_deg: float,
    layers: Sequence[Dict[str, object]],
    substrate: Dict[str, object],
    max_iterations: int = 200,
) -> Dict[str, object]:
    """Least-squares n/k/thickness regression for a film stack.

    Each layer dict: {"thickness_nm": guess, "cauchy_a": guess,
    "cauchy_b_um2": guess (default 0), "k": guess (default 0),
    "fit_thickness"/"fit_n"/"fit_k": bools (default True/True/False)}.
    The substrate dict supplies known optical constants ({'n':…, 'k':…}).

    Returns fitted parameters per layer, model Ψ/Δ curves, and RMS errors.
    """
    from scipy.optimize import least_squares

    psi = np.asarray(psi_deg, dtype=float)
    delta = np.asarray(delta_deg, dtype=float)
    lam = np.asarray(wavelength_nm, dtype=float)
    if not (psi.size == delta.size == lam.size):
        raise ValueError("psi_deg, delta_deg and wavelength_nm must have the same length")
    if psi.size < 3:
        raise ValueError("need at least 3 spectral points to fit")
    if not (0.0 < angle_of_incidence_deg < 90.0):
        raise ValueError("angle_of_incidence_deg must be between 0 and 90")
    if not layers:
        raise ValueError("at least one layer is required (use /analyze for bulk samples)")
    if np.any(lam <= 0):
        raise ValueError("wavelength_nm must be positive")

    sub_n = _substrate_index(substrate, lam)

    # Assemble the free-parameter vector + bounds from the layer specs.
    p0: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    slots: List[tuple[int, str]] = []  # (layer_idx, param_name)
    specs = []
    for i, spec in enumerate(layers):
        d = float(spec.get("thickness_nm", 100.0))
        a = float(spec.get("cauchy_a", 1.5))
        b = float(spec.get("cauchy_b_um2", 0.0))
        k = float(spec.get("k", 0.0))
        specs.append({"thickness_nm": d, "cauchy_a": a, "cauchy_b_um2": b, "k": k})
        if spec.get("fit_thickness", True):
            p0.append(d), lo.append(0.1), hi.append(50_000.0), slots.append((i, "thickness_nm"))
        if spec.get("fit_n", True):
            p0.append(a), lo.append(1.0), hi.append(5.0), slots.append((i, "cauchy_a"))
            p0.append(b), lo.append(-0.5), hi.append(0.5), slots.append((i, "cauchy_b_um2"))
        if spec.get("fit_k", False):
            p0.append(k), lo.append(0.0), hi.append(5.0), slots.append((i, "k"))
    if not p0:
        raise ValueError("no free parameters — enable fit_thickness/fit_n/fit_k on a layer")

    def apply_params(p: np.ndarray) -> List[Dict[str, float]]:
        current = [dict(s) for s in specs]
        for value, (li, name) in zip(p, slots):
            current[li][name] = float(value)
        return current

    def model(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        current = apply_params(p)
        stack = [
            (_cauchy_n(lam, s["cauchy_a"], s["cauchy_b_um2"], s["k"]), s["thickness_nm"])
            for s in current
        ]
        return stack_psi_delta(lam, angle_of_incidence_deg, stack, sub_n)

    def residuals(p: np.ndarray) -> np.ndarray:
        m_psi, m_delta = model(p)
        # Δ lives on a circle — compare via the shortest angular distance.
        d_delta = (m_delta - delta + 180.0) % 360.0 - 180.0
        return np.concatenate([m_psi - psi, d_delta])

    result = least_squares(
        residuals,
        x0=np.asarray(p0),
        bounds=(np.asarray(lo), np.asarray(hi)),
        max_nfev=max_iterations * max(1, len(p0)),
    )

    fitted = apply_params(result.x)
    m_psi, m_delta = model(result.x)
    d_delta = (m_delta - delta + 180.0) % 360.0 - 180.0
    return {
        "success": bool(result.success),
        "layers": fitted,
        "substrate": {"n": substrate.get("n"), "k": substrate.get("k", 0.0)},
        "angle_of_incidence_deg": angle_of_incidence_deg,
        "rmse_psi_deg": float(np.sqrt(np.mean((m_psi - psi) ** 2))),
        "rmse_delta_deg": float(np.sqrt(np.mean(d_delta**2))),
        "model_psi_deg": m_psi.tolist(),
        "model_delta_deg": m_delta.tolist(),
        "wavelength_nm": lam.tolist(),
        "n_iterations": int(result.nfev),
        "n_free_parameters": len(p0),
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

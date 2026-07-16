"""
Oxidation Physics - Deal-Grove Model
Comprehensive physics-based models for thermal oxidation of silicon
Based on the seminal Deal-Grove model (1965) and extensions
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
from scipy.optimize import fsolve
from scipy.integrate import quad

# ============================================================================
# Physical Constants
# ============================================================================


@dataclass
class OxidationConstants:
    """Physical constants for silicon oxidation"""

    R_GAS = 8.314  # J/(mol·K) - Universal gas constant
    AVOGADRO = 6.02214076e23  # 1/mol

    # SiO2 properties
    SIO2_DENSITY = 2.27e6  # g/m³ - Density of SiO2
    SIO2_MOLECULAR_WEIGHT = 60.08  # g/mol

    # Silicon properties
    SI_DENSITY = 2.33e6  # g/m³
    SI_MOLECULAR_WEIGHT = 28.09  # g/mol

    # Volume ratio
    VOLUME_RATIO = 2.27  # SiO2/Si consumed volume ratio


CONST = OxidationConstants()


# ============================================================================
# Deal-Grove Model
# ============================================================================


class DealGroveModel:
    """
    Deal-Grove model for thermal oxidation of silicon.

    The model describes oxide growth as:
    X² + AX = B(t + τ)

    Where:
    - X: oxide thickness
    - A: linear rate constant
    - B: parabolic rate constant
    - t: oxidation time
    - τ: time offset for initial oxide

    References:
    - Deal, B. E., & Grove, A. S. (1965). General Relationship for the
      Thermal Oxidation of Silicon. Journal of Applied Physics, 36(12), 3770-3778.
    """

    def __init__(
        self,
        oxidation_type: str = "dry",
        orientation: str = "100",
    ):
        """
        Initialize Deal-Grove model.

        Args:
            oxidation_type: "dry", "wet", "steam", or "pyrogenic"
            orientation: Silicon crystal orientation ("100" or "111")
        """
        self.oxidation_type = oxidation_type.lower()
        self.orientation = orientation

    def calculate_rate_constants(
        self,
        temperature_c: float,
        pressure_atm: float = 1.0,
    ) -> Tuple[float, float]:
        """
        Calculate Deal-Grove rate constants A and B.

        Args:
            temperature_c: Oxidation temperature in Celsius
            pressure_atm: Oxidation pressure in atmospheres

        Returns:
            Tuple of (A, B) rate constants
            A: Linear rate constant (μm)
            B: Parabolic rate constant (μm²/hr)
        """
        if pressure_atm <= 0:
            raise ValueError(f"pressure_atm must be > 0, got {pressure_atm}")
        T_K = temperature_c + 273.15
        k_eV = 8.617e-5  # Boltzmann constant (eV/K)

        # Literature Arrhenius parameterization (Deal & Grove 1965; Sze,
        # Semiconductor Devices). The PARABOLIC constant B and the LINEAR
        # constant B/A are the physical Arrhenius quantities; A is DERIVED
        # as B / (B/A). The previous revision Arrhenius-fit A directly with
        # a wrong sign convention (A grew with temperature) and carried a
        # B0 three orders of magnitude high (7.72e5 vs 7.72e2) — B(900°C,
        # dry) came out ~4 μm²/hr against the paper's ~0.004. Every
        # absolute magnitude downstream was off by ~1000x. (Phase 4.4)
        if self.oxidation_type == "dry":
            C1, Ea_B = 7.72e2, 1.23  # μm²/hr, eV  -> B
            C2, Ea_lin = 6.23e6, 2.00  # μm/hr,  eV  -> B/A
        elif self.oxidation_type in ["wet", "steam", "pyrogenic"]:
            C1, Ea_B = 3.86e2, 0.78
            C2, Ea_lin = 1.63e8, 2.05
        else:
            raise ValueError(f"Unknown oxidation type: {self.oxidation_type}")

        B = C1 * math.exp(-Ea_B / (k_eV * T_K))
        linear_rate = C2 * math.exp(-Ea_lin / (k_eV * T_K))  # = B/A

        # Pressure: both B (via the oxidant solubility C*) and B/A scale
        # ~linearly with partial pressure, so their ratio A is pressure-
        # independent (Deal & Grove eq. 12-13).
        B *= pressure_atm
        linear_rate *= pressure_atm

        A = B / linear_rate  # μm — pressure cancels

        # Orientation: the linear (interface-reaction) rate B/A is ~1.68x
        # faster on (111) than (100); the parabolic constant B is diffusion-
        # limited and orientation-independent. A = B/(B/A) shrinks accordingly.
        if self.orientation == "111":
            A /= 1.68

        return A, B

    def calculate_thickness(
        self,
        time_hours: float,
        temperature_c: float,
        pressure_atm: float = 1.0,
        initial_thickness_nm: float = 0.0,
    ) -> float:
        """
        Calculate oxide thickness using Deal-Grove equation.

        Solves: X² + AX = B(t + τ)

        Args:
            time_hours: Oxidation time in hours
            temperature_c: Temperature in Celsius
            pressure_atm: Pressure in atmospheres
            initial_thickness_nm: Initial oxide thickness in nm

        Returns:
            Final oxide thickness in nm
        """
        A, B = self.calculate_rate_constants(temperature_c, pressure_atm)

        # Convert initial thickness to microns
        X0_um = initial_thickness_nm / 1000.0

        # Calculate time offset τ for initial oxide
        if X0_um > 0:
            tau = (X0_um**2 + A * X0_um) / B
        else:
            tau = 0.0

        # Solve quadratic: X² + AX - B(t + τ) = 0
        # X = (-A + sqrt(A² + 4B(t + τ))) / 2

        discriminant = A**2 + 4 * B * (time_hours + tau)

        if discriminant < 0:
            raise ValueError("Negative discriminant in Deal-Grove equation")

        X_um = (-A + math.sqrt(discriminant)) / 2.0

        # Convert to nm
        thickness_nm = X_um * 1000.0

        return thickness_nm

    def calculate_growth_rate(
        self,
        current_thickness_nm: float,
        temperature_c: float,
        pressure_atm: float = 1.0,
    ) -> float:
        """
        Calculate instantaneous growth rate at given thickness.

        dX/dt = B / (2X + A)

        Args:
            current_thickness_nm: Current oxide thickness in nm
            temperature_c: Temperature in Celsius
            pressure_atm: Pressure in atmospheres

        Returns:
            Growth rate in nm/hr
        """
        A, B = self.calculate_rate_constants(temperature_c, pressure_atm)

        X_um = current_thickness_nm / 1000.0

        # dX/dt = B / (2X + A)
        if (2 * X_um + A) == 0:
            return 0.0

        rate_um_hr = B / (2 * X_um + A)

        # Convert to nm/hr
        rate_nm_hr = rate_um_hr * 1000.0

        return rate_nm_hr

    # Spec-test API aliases (Phase 4.4): the executable specs reference
    # these names; keep both spellings valid.
    def calculate_time(self, *args, **kwargs):
        return self.calculate_time_for_thickness(*args, **kwargs)

    def calculate_oxidation_rate(self, *args, **kwargs):
        return self.calculate_growth_rate(*args, **kwargs)

    def is_linear_regime(
        self,
        thickness_nm: float,
        temperature_c: float,
        pressure_atm: float = 1.0,
    ) -> bool:
        """
        Determine if oxidation is in linear regime.

        Linear regime when X << A, then X ≈ (B/A)·t
        Parabolic regime when X >> A, then X² ≈ B·t

        Args:
            thickness_nm: Current oxide thickness in nm
            temperature_c: Temperature in Celsius
            pressure_atm: Pressure in atmospheres

        Returns:
            True if in linear regime, False if parabolic
        """
        A, B = self.calculate_rate_constants(temperature_c, pressure_atm)

        X_um = thickness_nm / 1000.0

        # Linear regime if X < A/10
        return X_um < (A / 10.0)

    def calculate_time_for_thickness(
        self,
        target_thickness_nm: float,
        temperature_c: float,
        pressure_atm: float = 1.0,
        initial_thickness_nm: float = 0.0,
    ) -> float:
        """
        Calculate time required to achieve target thickness.

        Args:
            target_thickness_nm: Target oxide thickness in nm
            temperature_c: Temperature in Celsius
            pressure_atm: Pressure in atmospheres
            initial_thickness_nm: Initial oxide thickness in nm

        Returns:
            Required time in hours
        """
        A, B = self.calculate_rate_constants(temperature_c, pressure_atm)

        X_um = target_thickness_nm / 1000.0
        X0_um = initial_thickness_nm / 1000.0

        # Calculate time offset for initial oxide
        if X0_um > 0:
            tau = (X0_um**2 + A * X0_um) / B
        else:
            tau = 0.0

        # t = (X² + AX) / B - τ
        time_hours = (X_um**2 + A * X_um) / B - tau

        return max(0.0, time_hours)


# ============================================================================
# Extended Models
# ============================================================================


class ExtendedDealGroveModel(DealGroveModel):
    """
    Extended Deal-Grove model with corrections for:
    - Thin oxide regime (<10 nm)
    - High pressure effects
    - Chlorine-enhanced oxidation
    """

    def calculate_thickness_with_corrections(
        self,
        time_hours: float,
        temperature_c: float,
        pressure_atm: float = 1.0,
        initial_thickness_nm: float = 0.0,
        chlorine_content_ppm: float = 0.0,
    ) -> Dict[str, float]:
        """
        Calculate thickness with thin-oxide and chlorine corrections.

        Args:
            time_hours: Oxidation time
            temperature_c: Temperature
            pressure_atm: Pressure
            initial_thickness_nm: Initial thickness
            chlorine_content_ppm: HCl/Cl2 content in ppm

        Returns:
            Dictionary with thickness and corrections
        """
        # Base Deal-Grove thickness
        base_thickness = self.calculate_thickness(
            time_hours, temperature_c, pressure_atm, initial_thickness_nm
        )

        # Thin oxide correction (quantum tunneling effects)
        if base_thickness < 10.0:
            # Tunneling current enhances oxidation for very thin oxides
            tunneling_factor = math.exp(-base_thickness / 3.0)  # nm
            correction = tunneling_factor * 0.5  # nm
        else:
            correction = 0.0

        # Chlorine enhancement
        if chlorine_content_ppm > 0:
            # Chlorine catalyzes oxidation, ~10-20% rate increase per 100 ppm
            cl_factor = 1.0 + (chlorine_content_ppm / 100.0) * 0.15
        else:
            cl_factor = 1.0

        corrected_thickness = base_thickness * cl_factor + correction

        return {
            "thickness_nm": corrected_thickness,
            "base_thickness_nm": base_thickness,
            "thin_oxide_correction_nm": correction,
            "chlorine_enhancement_factor": cl_factor,
        }


# ============================================================================
# Multi-Step Oxidation
# ============================================================================


class MultiStepOxidation:
    """
    Handle multi-step oxidation processes with varying conditions.
    """

    def __init__(self, oxidation_type: str = "dry"):
        """Initialize multi-step oxidation calculator"""
        self.model = DealGroveModel(oxidation_type=oxidation_type)

    def calculate_multistep_thickness(
        self,
        steps: List[Dict[str, float]],
        initial_thickness_nm: float = 0.0,
    ) -> Dict[str, any]:
        """
        Calculate oxide thickness for multi-step process.

        Args:
            steps: List of oxidation steps, each with:
                - time_hours: Step duration
                - temperature_c: Step temperature
                - pressure_atm: Step pressure (optional)
            initial_thickness_nm: Initial oxide thickness

        Returns:
            Dictionary with final thickness and step-by-step results
        """
        current_thickness = initial_thickness_nm
        step_results = []

        for i, step in enumerate(steps):
            time_hours = step["time_hours"]
            temperature_c = step["temperature_c"]
            pressure_atm = step.get("pressure_atm", 1.0)

            # Calculate thickness after this step
            final_thickness = self.model.calculate_thickness(
                time_hours=time_hours,
                temperature_c=temperature_c,
                pressure_atm=pressure_atm,
                initial_thickness_nm=current_thickness,
            )

            growth = final_thickness - current_thickness

            step_results.append(
                {
                    "step": i + 1,
                    "initial_thickness_nm": current_thickness,
                    "final_thickness_nm": final_thickness,
                    "growth_nm": growth,
                    "temperature_c": temperature_c,
                    "time_hours": time_hours,
                    "pressure_atm": pressure_atm,
                }
            )

            current_thickness = final_thickness

        return {
            "final_thickness_nm": current_thickness,
            "total_growth_nm": current_thickness - initial_thickness_nm,
            "steps": step_results,
        }


# ============================================================================
# Oxidation Profile Calculator
# ============================================================================


class OxidationProfileCalculator:
    """
    Calculate oxidation profiles for non-planar structures.
    Accounts for orientation-dependent oxidation rates.
    """

    @staticmethod
    def calculate_trench_oxidation(
        trench_depth_nm: float,
        trench_width_nm: float,
        planar_thickness_nm: float,
        aspect_ratio_factor: float = 0.7,
    ) -> Dict[str, float]:
        """
        Calculate oxide thickness in trenches.

        High aspect ratio trenches have reduced oxidation due to:
        - Limited oxidant diffusion
        - Stress effects

        Args:
            trench_depth_nm: Trench depth
            trench_width_nm: Trench width
            planar_thickness_nm: Oxide thickness on planar surface
            aspect_ratio_factor: Reduction factor (0-1)

        Returns:
            Dictionary with thickness at various trench locations
        """
        aspect_ratio = trench_depth_nm / trench_width_nm

        # Reduction factor based on aspect ratio
        # Higher aspect ratio → more reduction
        reduction = 1.0 / (1.0 + aspect_ratio_factor * aspect_ratio)

        return {
            "planar_thickness_nm": planar_thickness_nm,
            "trench_top_thickness_nm": planar_thickness_nm,
            "trench_sidewall_thickness_nm": planar_thickness_nm * reduction,
            "trench_bottom_thickness_nm": planar_thickness_nm * reduction * 0.8,
            "aspect_ratio": aspect_ratio,
            "reduction_factor": reduction,
        }


# ============================================================================
# Oxidation Process Simulator
# ============================================================================


class OxidationSimulator:
    """
    Complete oxidation process simulator with temperature ramping.
    """

    def __init__(self, oxidation_type: str = "dry"):
        """Initialize oxidation simulator"""
        self.model = DealGroveModel(oxidation_type=oxidation_type)

    def simulate_process(
        self,
        temperature_profile: List[Tuple[float, float]],  # [(time_hr, temp_c), ...]
        pressure_atm: float = 1.0,
        initial_thickness_nm: float = 0.0,
        time_step_hours: float = 0.1,
    ) -> Dict[str, any]:
        """
        Simulate oxidation with arbitrary temperature profile.

        Args:
            temperature_profile: List of (time, temperature) points
            pressure_atm: Oxidation pressure
            initial_thickness_nm: Initial oxide
            time_step_hours: Simulation time step

        Returns:
            Dictionary with time-series results
        """
        # Interpolate temperature profile
        times = [t for t, _ in temperature_profile]
        temps = [T for _, T in temperature_profile]

        max_time = max(times)

        # Time array
        t_array = np.arange(0, max_time + time_step_hours, time_step_hours)

        # Interpolate temperatures
        T_array = np.interp(t_array, times, temps)

        # Simulate step-by-step
        thickness_array = [initial_thickness_nm]
        current_thickness = initial_thickness_nm

        for i in range(1, len(t_array)):
            dt = time_step_hours
            T = T_array[i]

            # Calculate growth in this time step
            final_thickness = self.model.calculate_thickness(
                time_hours=dt,
                temperature_c=T,
                pressure_atm=pressure_atm,
                initial_thickness_nm=current_thickness,
            )

            thickness_array.append(final_thickness)
            current_thickness = final_thickness

        return {
            "time_hours": t_array.tolist(),
            "temperature_c": T_array.tolist(),
            "thickness_nm": thickness_array,
            "final_thickness_nm": thickness_array[-1],
        }


# ============================================================================
# Utility Functions
# ============================================================================


def calculate_silicon_consumption(oxide_thickness_nm: float) -> float:
    """
    Calculate silicon consumed to form oxide.

    Si + O2 → SiO2
    1 Si atom → 1 SiO2 molecule

    Args:
        oxide_thickness_nm: Oxide thickness in nm

    Returns:
        Silicon consumed in nm
    """
    # Volume ratio: 2.27 volume of SiO2 per volume of Si consumed
    # So Si consumed = oxide_thickness / 2.27 ≈ oxide_thickness * 0.44

    si_consumed_nm = oxide_thickness_nm / CONST.VOLUME_RATIO

    return si_consumed_nm


def estimate_stress(
    oxide_thickness_nm: float,
    temperature_c: float,
    oxidation_type: str = "dry",
) -> Dict[str, float]:
    """
    Estimate oxide stress (simplified model).

    Oxide stress arises from:
    - Volume expansion during growth
    - Thermal expansion mismatch during cooldown

    Args:
        oxide_thickness_nm: Oxide thickness
        temperature_c: Oxidation temperature
        oxidation_type: "dry" or "wet"

    Returns:
        Dictionary with stress estimates
    """
    # Simplified stress model
    # Dry oxide: compressive stress ~300 MPa
    # Wet oxide: tensile stress ~50-150 MPa

    if oxidation_type == "dry":
        intrinsic_stress_mpa = -300.0  # Compressive
    else:
        intrinsic_stress_mpa = 100.0  # Tensile

    # Thermal stress from cooldown (simplified)
    # Δα = 0.5 ppm/K (Si-SiO2 thermal expansion difference)
    # σ_thermal = E * Δα * ΔT / (1-ν)

    delta_T = temperature_c - 25.0  # Cooldown to room temp
    thermal_stress_mpa = -delta_T * 0.3  # Simplified

    total_stress_mpa = intrinsic_stress_mpa + thermal_stress_mpa

    return {
        "total_stress_mpa": total_stress_mpa,
        "intrinsic_stress_mpa": intrinsic_stress_mpa,
        "thermal_stress_mpa": thermal_stress_mpa,
        "stress_type": "compressive" if total_stress_mpa < 0 else "tensile",
    }


# ============================================================================
# Recipe-level helpers — multi-step oxidation with heterogeneous step types
# ============================================================================


@dataclass
class OxidationStep:
    """
    One step of an oxidation recipe.

    Distinct from `MultiStepOxidation` (which is locked to a single
    oxidation_type across all steps); `OxidationStep` carries its own
    `type` so a recipe can interleave dry / wet / densification steps.
    """

    type: str
    temperature_c: float
    duration_minutes: float
    pressure_atm: float = 1.0
    orientation: str = "100"


@dataclass
class OxidationRecipe:
    """
    Ordered list of OxidationStep instances executed end-to-end.

    Each step uses the previous step's final oxide thickness as its
    initial thickness, so the recipe naturally captures the parabolic
    growth slowdown of thicker oxides.

    `execute()` returns a dict shaped:
        {
            "final_thickness_nm": float,
            "total_growth_nm": float,
            "thermal_budget": float,   # ΣTcelsius * t_hours (engineer-friendly metric)
            "steps": [
                {"step": 1, "type": "dry", "temperature_c": ...,
                 "duration_minutes": ..., "thickness_nm": cumulative_thickness},
                ...
            ],
        }
    """

    steps: List[OxidationStep]

    def execute(self, initial_thickness_nm: float = 0.0) -> Dict[str, Any]:
        current_thickness = float(initial_thickness_nm)
        step_results: List[Dict[str, Any]] = []
        thermal_budget = 0.0

        for idx, step in enumerate(self.steps, start=1):
            model = DealGroveModel(oxidation_type=step.type, orientation=step.orientation)
            time_hours = step.duration_minutes / 60.0
            final_thickness = model.calculate_thickness(
                time_hours=time_hours,
                temperature_c=step.temperature_c,
                pressure_atm=step.pressure_atm,
                initial_thickness_nm=current_thickness,
            )
            growth = final_thickness - current_thickness
            thermal_budget += step.temperature_c * time_hours

            step_results.append(
                {
                    "step": idx,
                    "type": step.type,
                    "temperature_c": step.temperature_c,
                    "duration_minutes": step.duration_minutes,
                    "pressure_atm": step.pressure_atm,
                    "initial_thickness_nm": current_thickness,
                    "thickness_nm": final_thickness,
                    "growth_nm": growth,
                }
            )
            current_thickness = final_thickness

        return {
            "final_thickness_nm": current_thickness,
            "total_growth_nm": current_thickness - float(initial_thickness_nm),
            "thermal_budget": thermal_budget,
            "steps": step_results,
        }


def calculate_total_oxidation(
    oxidation_type: str,
    temperature_c: float,
    time_hours: float,
    pressure_atm: float = 1.0,
    initial_thickness_nm: float = 0.0,
    orientation: str = "100",
) -> Dict[str, float]:
    """
    Convenience wrapper around `DealGroveModel.calculate_thickness`.

    Returns a flat dict with the final thickness plus the average growth
    rate over the step. Useful for one-shot calculations from API
    handlers or notebooks where instantiating the model class is noise.
    """
    model = DealGroveModel(oxidation_type=oxidation_type, orientation=orientation)
    final_thickness = model.calculate_thickness(
        time_hours=time_hours,
        temperature_c=temperature_c,
        pressure_atm=pressure_atm,
        initial_thickness_nm=initial_thickness_nm,
    )
    growth = final_thickness - initial_thickness_nm
    rate = growth / time_hours if time_hours > 0 else 0.0
    return {
        "thickness_nm": final_thickness,
        "growth_nm": growth,
        "oxidation_rate_nm_hr": rate,
        "oxidation_type": oxidation_type,
        "temperature_c": temperature_c,
        "time_hours": time_hours,
        "pressure_atm": pressure_atm,
    }

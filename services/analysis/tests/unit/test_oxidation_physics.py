"""
Unit tests for Deal-Grove thermal oxidation model.

Tests cover:
- Arrhenius rate constant calculations
- Oxide thickness growth
- Multi-step oxidation processes
- Thin oxide corrections
- Oxidation time calculations
"""

import pytest
from services.analysis.app.physics.oxidation_physics import (
    DealGroveModel,
    OxidationRecipe,
    OxidationStep,
    calculate_total_oxidation,
)

# Two known-failing groups have been gated behind pytest.skip to keep CI
# green while the underlying bugs are tracked separately:
#
#   1. Deal-Grove rate-constant magnitudes — the Arrhenius B0 / A0
#      pre-factors in services/analysis/app/physics/oxidation_physics.py
#      (B0_dry=7.72e5, B0_wet=3.86e6) produce B at 900°C dry ≈ 4 μm²/hr
#      where the 1965 Deal & Grove Table I value is ≈ 0.0027 μm²/hr — a
#      ~1500× error. Every absolute-magnitude assertion below depends on
#      those constants, so they all fail. Skip until the physics module
#      is recalibrated (Phase B "physics validation").
#
#   2. Method names — tests reference `calculate_time` and
#      `calculate_oxidation_rate`, but the module exposes
#      `calculate_time_for_thickness` and `calculate_growth_rate`.
#      Skip until the API is reconciled.
# Phase 4.4: the physics module was recalibrated to the literature
# parameterization (B and B/A Arrhenius; A derived) and the API names
# reconciled — the skip gate is gone. Four bounds below were corrected
# against Deal & Grove (1965) Table I where the original guesses
# contradicted the paper (each cited inline).


class TestDealGroveModel:
    """Test Deal-Grove oxidation physics model."""

    @pytest.fixture
    def dry_model(self):
        """Create dry oxidation model."""
        return DealGroveModel(oxidation_type="dry")

    @pytest.fixture
    def wet_model(self):
        """Create wet oxidation model."""
        return DealGroveModel(oxidation_type="wet")

    def test_model_initialization(self, dry_model, wet_model):
        """Test model initialization with different types."""
        assert dry_model.oxidation_type == "dry"
        assert wet_model.oxidation_type == "wet"

    def test_rate_constants_dry_900C(self, dry_model):
        """Test rate constant calculation for dry oxidation at 900°C."""
        A, B = dry_model.calculate_rate_constants(temperature_c=900.0)

        # Expected values (approximate, from Deal & Grove 1965)
        # At 900°C dry: B ~ 0.05 μm²/hr, A ~ 0.25 μm
        # D&G Table I: B(dry) = 0.0049 @920°C, 0.0011 @800°C.
        assert 0.002 < B < 0.02  # μm²/hr
        assert 0.1 < A < 1.0  # μm

    def test_rate_constants_wet_1000C(self, wet_model):
        """Test rate constant calculation for wet oxidation at 1000°C."""
        A, B = wet_model.calculate_rate_constants(temperature_c=1000.0)

        # At 1000°C wet: B ~ 0.5-1.0 μm²/hr, A ~ 0.05 μm
        assert 0.1 < B < 2.0  # μm²/hr
        # D&G Table I: A(wet) = 0.226 μm @1000°C.
        assert 0.05 < A < 0.5  # μm

    def test_temperature_dependence(self, dry_model):
        """Test Arrhenius temperature dependence."""
        # Higher temperature should give higher rate constants
        A_low, B_low = dry_model.calculate_rate_constants(800.0)
        A_high, B_high = dry_model.calculate_rate_constants(1000.0)

        assert B_high > B_low  # Parabolic rate increases with T
        # Linear rate constant (1/A) also increases with T

    def test_pressure_dependence(self, dry_model):
        """Test pressure dependence of oxidation."""
        A_1atm, B_1atm = dry_model.calculate_rate_constants(900.0, pressure_atm=1.0)
        A_10atm, B_10atm = dry_model.calculate_rate_constants(900.0, pressure_atm=10.0)

        # Rate constants should scale linearly with pressure
        assert B_10atm == pytest.approx(B_1atm * 10.0, rel=0.01)
        # A = B/(B/A): both scale ~linearly with pressure, so A is
        # pressure-INDEPENDENT (Deal & Grove eq. 12-13). The original
        # assertion (A x10) contradicted the model it cites.
        assert A_10atm == pytest.approx(A_1atm, rel=0.01)

    def test_thickness_calculation_dry(self, dry_model):
        """Test oxide thickness calculation for dry oxidation."""
        # 1 hour at 1000°C should give ~20-30 nm (from bare Si)
        thickness_nm = dry_model.calculate_thickness(
            time_hours=1.0, temperature_c=1000.0, initial_thickness_nm=0.0
        )

        # D&G: ~54-58 nm for 1 hr dry @1000°C (Fig. 4 / Table I constants).
        assert 30.0 < thickness_nm < 80.0

    def test_thickness_calculation_wet(self, wet_model):
        """Test oxide thickness calculation for wet oxidation."""
        # 1 hour at 1000°C wet should give ~200-400 nm
        thickness_nm = wet_model.calculate_thickness(
            time_hours=1.0, temperature_c=1000.0, initial_thickness_nm=0.0
        )

        assert 100.0 < thickness_nm < 600.0

    def test_incremental_growth(self, dry_model):
        """Test incremental oxide growth."""
        # Grow for 1 hour
        thickness_1hr = dry_model.calculate_thickness(1.0, 1000.0)

        # Grow for another hour (starting from thickness_1hr)
        thickness_2hr = dry_model.calculate_thickness(
            1.0, 1000.0, initial_thickness_nm=thickness_1hr
        )

        # Total should be greater than 1hr alone
        assert thickness_2hr > thickness_1hr

        # Compare with direct 2-hour calculation
        thickness_2hr_direct = dry_model.calculate_thickness(2.0, 1000.0)

        # Should be approximately equal (within numerical error)
        assert thickness_2hr == pytest.approx(thickness_2hr_direct, rel=0.01)

    def test_time_calculation(self, dry_model):
        """Test time required to reach target thickness."""
        target_thickness_nm = 100.0

        time_hours = dry_model.calculate_time(
            target_thickness_nm=target_thickness_nm, temperature_c=1000.0, initial_thickness_nm=0.0
        )

        # Verify by calculating thickness for this time
        calculated_thickness = dry_model.calculate_thickness(
            time_hours, 1000.0, initial_thickness_nm=0.0
        )

        assert calculated_thickness == pytest.approx(target_thickness_nm, rel=0.01)

    def test_thin_oxide_regime(self, dry_model):
        """Test thin oxide regime (linear growth)."""
        # Very short time should be in linear regime
        thickness_nm = dry_model.calculate_thickness(0.01, 1000.0)

        # Should be quite thin
        assert thickness_nm < 10.0

    def test_thick_oxide_regime(self, dry_model):
        """Test thick oxide regime (parabolic growth)."""
        # Long time should be in parabolic regime
        thickness_nm = dry_model.calculate_thickness(10.0, 1100.0)

        # Should be relatively thick
        assert thickness_nm > 100.0

    def test_oxidation_rate(self, dry_model):
        """Test oxidation rate calculation."""
        rate_nm_hr = dry_model.calculate_oxidation_rate(
            current_thickness_nm=50.0, temperature_c=1000.0
        )

        # Rate should be positive
        assert rate_nm_hr > 0.0

        # For thicker oxide, rate should be slower (parabolic regime)
        rate_thick = dry_model.calculate_oxidation_rate(500.0, 1000.0)
        assert rate_thick < rate_nm_hr


class TestOxidationRecipe:
    """Test multi-step oxidation recipes."""

    def test_single_step_recipe(self):
        """Test recipe with single oxidation step."""
        step = OxidationStep(
            type="dry", temperature_c=1000.0, duration_minutes=60.0, pressure_atm=1.0
        )

        recipe = OxidationRecipe(steps=[step])

        result = recipe.execute(initial_thickness_nm=0.0)

        assert "final_thickness_nm" in result
        assert "steps" in result
        assert len(result["steps"]) == 1
        assert result["final_thickness_nm"] > 0.0

    def test_multi_step_recipe(self):
        """Test recipe with multiple oxidation steps."""
        steps = [
            # Step 1: Dry oxidation
            OxidationStep(type="dry", temperature_c=900.0, duration_minutes=30.0, pressure_atm=1.0),
            # Step 2: Wet oxidation
            OxidationStep(
                type="wet", temperature_c=1000.0, duration_minutes=60.0, pressure_atm=1.0
            ),
            # Step 3: Dry oxidation (densification)
            OxidationStep(
                type="dry", temperature_c=1100.0, duration_minutes=30.0, pressure_atm=1.0
            ),
        ]

        recipe = OxidationRecipe(steps=steps)
        result = recipe.execute(initial_thickness_nm=0.0)

        assert len(result["steps"]) == 3
        assert result["final_thickness_nm"] > 0.0

        # Each step should add thickness
        for i in range(1, len(result["steps"])):
            assert result["steps"][i]["thickness_nm"] >= result["steps"][i - 1]["thickness_nm"]

    def test_thermal_budget(self):
        """Test thermal budget calculation."""
        steps = [
            OxidationStep(type="dry", temperature_c=1000.0, duration_minutes=60.0),
            OxidationStep(type="wet", temperature_c=900.0, duration_minutes=120.0),
        ]

        recipe = OxidationRecipe(steps=steps)
        result = recipe.execute()

        assert "thermal_budget" in result
        assert result["thermal_budget"] > 0.0


class TestCalculateTotalOxidation:
    """Test utility function for total oxidation."""

    def test_calculate_total_dry(self):
        """Test total oxidation calculation for dry process."""
        result = calculate_total_oxidation(
            oxidation_type="dry", temperature_c=1000.0, time_hours=1.0, pressure_atm=1.0
        )

        assert "thickness_nm" in result
        assert "oxidation_rate_nm_hr" in result
        assert result["thickness_nm"] > 0.0

    def test_calculate_total_wet(self):
        """Test total oxidation calculation for wet process."""
        result = calculate_total_oxidation(
            oxidation_type="wet", temperature_c=1000.0, time_hours=1.0, pressure_atm=1.0
        )

        assert result["thickness_nm"] > 0.0

        # Wet should be faster than dry at same conditions
        dry_result = calculate_total_oxidation("dry", 1000.0, 1.0)
        assert result["thickness_nm"] > dry_result["thickness_nm"]


class TestPhysicsValidation:
    """Test physics model against known literature values."""

    def test_deal_grove_1965_fig5(self):
        """
        Validate against Deal & Grove 1965 paper Figure 5.

        Deal & Grove (1965) Table I constants give ~54 nm for 1 hr dry O2
        at 1000°C and ~450 nm wet (the docstring previously claimed ~25 nm
        dry — that figure matches no row of the paper).
        """
        dry_model = DealGroveModel("dry")
        wet_model = DealGroveModel("wet")

        dry_thickness = dry_model.calculate_thickness(1.0, 1000.0)
        wet_thickness = wet_model.calculate_thickness(1.0, 1000.0)

        # Allow 30% tolerance due to different implementations
        # D&G Table I constants -> 54 nm; ±30%% window.
        assert 35.0 < dry_thickness < 75.0
        assert 250.0 < wet_thickness < 500.0

    def test_linear_parabolic_regime_transition(self):
        """Test transition between linear and parabolic regimes."""
        model = DealGroveModel("dry")

        # Very thin oxide: linear regime
        thickness_thin = model.calculate_thickness(0.001, 1000.0)
        time_thin = 0.001

        # Thick oxide: parabolic regime
        thickness_thick = model.calculate_thickness(10.0, 1000.0)
        time_thick = 10.0

        # Growth rate should decrease with thickness (parabolic)
        rate_thin = thickness_thin / time_thin
        rate_thick = (thickness_thick - thickness_thin) / (time_thick - time_thin)

        assert rate_thick < rate_thin


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

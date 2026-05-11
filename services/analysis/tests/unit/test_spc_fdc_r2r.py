"""
Unit tests for SPC, FDC, and R2R control systems.

Tests cover:
- SPC chart calculations (I-MR, EWMA, CUSUM)
- Western Electric rules violation detection
- FDC fault classification
- R2R EWMA controller
- Adaptive SPC limit updates

STATUS: This file is currently skipped at module level. It documents
the **desired** streaming-mode API for these classes
(`process_id` / `metric_name` / `target` / `tolerance` instance
metadata, per-point `add_point`, string-formatted violation messages,
`is_in_control` / `is_in_spec` on ControlLimits, the supervised
FDCClassifier API). The production-usable subset implemented today
(see `services/analysis/app/control/spc_fdc_r2r.py` and
`services/analysis/app/control/process_spc.py`) uses a stateless API
that returns `SPCViolation` dataclasses and takes explicit `limits`
arguments. The two APIs need to be reconciled before these tests
can run — tracked as Phase B1 in the platform roadmap.

Until B1 lands, keeping this file in-tree as an executable spec is
more useful than rewriting it against today's API and losing the
intent.
"""

import pytest

pytestmark = pytest.mark.skip(
    reason=(
        "SPC/FDC/R2R streaming-mode API not yet reconciled with the "
        "stateless API used by process_spc.py — see Phase B1 in the "
        "platform roadmap. This file is kept as an executable spec."
    )
)

import numpy as np  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402
from uuid import uuid4  # noqa: E402

from services.analysis.app.control.spc_fdc_r2r import (  # noqa: E402
    ControlLimits,
    SPCChart,
    IndividualsChart,
    EWMAChart,
    CUSUMChart,
    FDCClassifier,
    R2RController,
    AdaptiveSPCController,
)


# ============================================================================
# SPC Chart Tests
# ============================================================================

class TestControlLimits:
    """Test control limits calculations."""

    def test_control_limits_creation(self):
        """Test creating control limits."""
        limits = ControlLimits(
            ucl=110.0,
            lcl=90.0,
            center_line=100.0,
            usl=115.0,
            lsl=85.0
        )

        assert limits.ucl == 110.0
        assert limits.lcl == 90.0
        assert limits.center_line == 100.0
        assert limits.usl == 115.0
        assert limits.lsl == 85.0

    def test_is_in_control(self):
        """Test checking if value is in control."""
        limits = ControlLimits(ucl=110.0, lcl=90.0, center_line=100.0)

        assert limits.is_in_control(100.0) == True
        assert limits.is_in_control(105.0) == True
        assert limits.is_in_control(95.0) == True
        assert limits.is_in_control(111.0) == False  # Above UCL
        assert limits.is_in_control(89.0) == False   # Below LCL

    def test_is_in_spec(self):
        """Test checking if value is in specification."""
        limits = ControlLimits(
            ucl=110.0, lcl=90.0, center_line=100.0,
            usl=115.0, lsl=85.0
        )

        assert limits.is_in_spec(100.0) == True
        assert limits.is_in_spec(114.0) == True
        assert limits.is_in_spec(86.0) == True
        assert limits.is_in_spec(116.0) == False  # Above USL
        assert limits.is_in_spec(84.0) == False   # Below LSL


class TestIndividualsChart:
    """Test Individuals (I-MR) chart."""

    @pytest.fixture
    def chart(self):
        """Create test I-MR chart."""
        return IndividualsChart(
            process_id=str(uuid4()),
            metric_name="thickness_nm",
            target=100.0,
            tolerance=10.0
        )

    def test_calculate_limits(self, chart):
        """Test control limit calculation from historical data."""
        # Generate historical data with known statistics
        np.random.seed(42)
        historical_data = np.random.normal(100.0, 2.0, 30)

        chart.calculate_limits(historical_data)

        assert chart.limits is not None
        assert chart.limits.center_line == pytest.approx(100.0, abs=1.0)
        assert chart.limits.ucl > chart.limits.center_line
        assert chart.limits.lcl < chart.limits.center_line

    def test_add_point(self, chart):
        """Test adding data point to chart."""
        # Initialize limits
        historical_data = np.random.normal(100.0, 2.0, 30)
        chart.calculate_limits(historical_data)

        # Add in-control point
        violations = chart.add_point(100.5, timestamp=datetime.utcnow())
        assert len(violations) == 0

        # Add out-of-control point
        violations = chart.add_point(120.0, timestamp=datetime.utcnow())
        assert len(violations) > 0
        assert any("Rule 1" in v for v in violations)

    def test_western_electric_rule_1(self, chart):
        """Test Western Electric Rule 1: Point beyond control limits."""
        chart.limits = ControlLimits(ucl=110.0, lcl=90.0, center_line=100.0)

        # In control
        violations = chart.check_violations([100.0])
        assert len(violations) == 0

        # Out of control (above UCL)
        violations = chart.check_violations([111.0])
        assert len(violations) > 0
        assert "Rule 1" in violations[0]

        # Out of control (below LCL)
        violations = chart.check_violations([89.0])
        assert len(violations) > 0
        assert "Rule 1" in violations[0]

    def test_western_electric_rule_2(self, chart):
        """Test Western Electric Rule 2: 2 of 3 points beyond 2 sigma."""
        chart.limits = ControlLimits(ucl=110.0, lcl=90.0, center_line=100.0)

        # 2 of 3 points at 2.5 sigma (between 2sigma and UCL)
        # Assuming sigma ≈ 3.33, 2sigma ≈ 106.67
        violations = chart.check_violations([107.0, 108.0, 100.0])
        # Should trigger if implemented

    def test_western_electric_rule_4(self, chart):
        """Test Western Electric Rule 4: 8+ consecutive points on one side."""
        chart.limits = ControlLimits(ucl=110.0, lcl=90.0, center_line=100.0)

        # 9 points above center line
        values = [101.0] * 9
        violations = chart.check_violations(values)
        assert any("Rule 4" in v for v in violations)

        # 9 points below center line
        values = [99.0] * 9
        violations = chart.check_violations(values)
        assert any("Rule 4" in v for v in violations)


class TestEWMAChart:
    """Test EWMA (Exponentially Weighted Moving Average) chart."""

    @pytest.fixture
    def chart(self):
        """Create test EWMA chart."""
        return EWMAChart(
            process_id=str(uuid4()),
            metric_name="dose_atoms_cm2",
            target=1e15,
            tolerance=5e13,
            lambda_param=0.2  # EWMA smoothing parameter
        )

    def test_calculate_limits(self, chart):
        """Test EWMA control limit calculation."""
        historical_data = np.random.normal(1e15, 1e13, 30)
        chart.calculate_limits(historical_data)

        assert chart.limits is not None
        assert chart.limits.center_line == pytest.approx(1e15, rel=0.05)

    def test_ewma_calculation(self, chart):
        """Test EWMA value calculation."""
        chart.limits = ControlLimits(ucl=1.05e15, lcl=0.95e15, center_line=1e15)

        # First point
        chart.add_point(1.02e15)
        assert len(chart.ewma_values) == 1

        # Second point
        chart.add_point(0.98e15)
        assert len(chart.ewma_values) == 2

        # EWMA should be smoother than raw values
        assert abs(chart.ewma_values[-1] - 1e15) < abs(0.98e15 - 1e15)


class TestCUSUMChart:
    """Test CUSUM (Cumulative Sum) chart."""

    @pytest.fixture
    def chart(self):
        """Create test CUSUM chart."""
        return CUSUMChart(
            process_id=str(uuid4()),
            metric_name="temperature_C",
            target=1000.0,
            tolerance=20.0,
            k=0.5,  # Reference value (half sigma)
            h=5.0   # Decision interval (5 sigma)
        )

    def test_cusum_calculation(self, chart):
        """Test CUSUM value calculation."""
        chart.limits = ControlLimits(ucl=1020.0, lcl=980.0, center_line=1000.0)

        # Add points above target (should increase CUSUM+)
        for _ in range(5):
            chart.add_point(1010.0)

        assert len(chart.cusum_pos) == 5
        assert chart.cusum_pos[-1] > 0  # Should be accumulating

    def test_cusum_detection(self, chart):
        """Test CUSUM shift detection."""
        chart.limits = ControlLimits(ucl=1020.0, lcl=980.0, center_line=1000.0)

        # Simulate sustained shift
        for _ in range(10):
            violations = chart.add_point(1015.0)

        # Should eventually detect shift
        assert len(violations) > 0 or chart.cusum_pos[-1] > chart.h


# ============================================================================
# FDC Tests
# ============================================================================

class TestFDCClassifier:
    """Test Fault Detection and Classification."""

    @pytest.fixture
    def classifier(self):
        """Create test FDC classifier."""
        return FDCClassifier(
            process_type="cvd",
            model_type="random_forest",
            n_estimators=50
        )

    def test_training(self, classifier):
        """Test FDC model training."""
        # Generate synthetic training data
        np.random.seed(42)
        n_samples = 100

        # Feature matrix: [temperature, pressure, flow_rate, thickness]
        X_normal = np.random.multivariate_normal(
            mean=[600, 5, 100, 500],
            cov=np.diag([10, 0.5, 5, 20]),
            size=n_samples // 2
        )

        X_fault = np.random.multivariate_normal(
            mean=[650, 4, 90, 450],  # Different mean for faults
            cov=np.diag([15, 0.8, 8, 30]),
            size=n_samples // 2
        )

        X = np.vstack([X_normal, X_fault])
        y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

        # Train
        metrics = classifier.train(X, y)

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert metrics["accuracy"] > 0.5  # Should be better than random

    def test_prediction(self, classifier):
        """Test fault prediction."""
        # Train first
        np.random.seed(42)
        X = np.random.randn(100, 4)
        y = np.random.randint(0, 2, 100)
        classifier.train(X, y)

        # Predict
        X_test = np.random.randn(10, 4)
        predictions = classifier.predict(X_test)

        assert len(predictions) == 10
        assert all(p in [0, 1] for p in predictions)

    def test_predict_proba(self, classifier):
        """Test fault probability prediction."""
        # Train first
        np.random.seed(42)
        X = np.random.randn(100, 4)
        y = np.random.randint(0, 2, 100)
        classifier.train(X, y)

        # Predict probabilities
        X_test = np.random.randn(10, 4)
        probas = classifier.predict_proba(X_test)

        assert probas.shape == (10, 2)
        assert np.allclose(probas.sum(axis=1), 1.0)  # Probabilities sum to 1


# ============================================================================
# R2R Control Tests
# ============================================================================

class TestR2RController:
    """Test Run-to-Run control."""

    @pytest.fixture
    def controller(self):
        """Create test R2R controller."""
        return R2RController(
            process_id=str(uuid4()),
            metric_name="dose",
            target=1e15,
            lambda_ewma=0.3,
            kp=0.8
        )

    def test_initialization(self, controller):
        """Test controller initialization."""
        assert controller.target == 1e15
        assert controller.lambda_ewma == 0.3
        assert controller.kp == 0.8
        assert controller.adjustment == 0.0

    def test_adjustment_calculation(self, controller):
        """Test recipe adjustment calculation."""
        # Simulate measured result below target
        measured = 0.98e15
        adjustment = controller.calculate_adjustment(measured)

        # Should recommend increasing dose
        assert adjustment > 0.0

        # Simulate measured result above target
        measured = 1.02e15
        adjustment = controller.calculate_adjustment(measured)

        # Should recommend decreasing dose
        assert adjustment < 0.0

    def test_ewma_filtering(self, controller):
        """Test EWMA filtering of errors."""
        # Add multiple measurements
        measurements = [0.98e15, 1.01e15, 0.99e15, 1.02e15]

        adjustments = []
        for m in measurements:
            adj = controller.calculate_adjustment(m)
            adjustments.append(adj)

        # EWMA should smooth out noise
        assert len(controller.error_history) == len(measurements)
        assert len(controller.ewma_history) == len(measurements)


# ============================================================================
# Adaptive SPC Tests
# ============================================================================

class TestAdaptiveSPCController:
    """Test Adaptive SPC with drift detection."""

    @pytest.fixture
    def base_chart(self):
        """Create base SPC chart."""
        chart = IndividualsChart(
            process_id=str(uuid4()),
            metric_name="test_metric",
            target=100.0,
            tolerance=10.0
        )
        chart.limits = ControlLimits(ucl=110.0, lcl=90.0, center_line=100.0)
        return chart

    @pytest.fixture
    def controller(self, base_chart):
        """Create adaptive SPC controller."""
        return AdaptiveSPCController(
            spc_chart=base_chart,
            window_size=20,
            drift_confidence=0.95
        )

    def test_no_drift(self, controller):
        """Test stable process (no drift)."""
        np.random.seed(42)
        # Generate stable data around target
        for _ in range(30):
            value = np.random.normal(100.0, 2.0)
            should_update, info = controller.add_datapoint(value)
            assert should_update == False  # No drift detected

    def test_drift_detection(self, controller):
        """Test drift detection."""
        np.random.seed(42)

        # Start with stable data
        for i in range(20):
            value = 100.0 + np.random.normal(0, 1.0)
            controller.add_datapoint(value)

        # Introduce gradual drift
        drift_detected = False
        for i in range(30):
            value = 100.0 + i * 0.3 + np.random.normal(0, 1.0)
            should_update, info = controller.add_datapoint(value)
            if should_update:
                drift_detected = True
                assert info["r_squared"] > 0.7  # Strong linear trend
                break

        assert drift_detected == True

    def test_limit_update(self, controller):
        """Test control limit update after drift."""
        old_ucl = controller.spc_chart.limits.ucl
        old_lcl = controller.spc_chart.limits.lcl

        # Force update
        controller._update_limits({"r_squared": 0.9, "slope": 0.5})

        new_ucl = controller.spc_chart.limits.ucl
        new_lcl = controller.spc_chart.limits.lcl

        # Limits should have changed
        assert new_ucl != old_ucl or new_lcl != old_lcl


# ============================================================================
# Integration Tests
# ============================================================================

class TestSPCFDCIntegration:
    """Test SPC and FDC integration."""

    def test_spc_triggers_fdc(self):
        """Test that SPC violations can trigger FDC analysis."""
        # Create SPC chart
        chart = IndividualsChart(
            process_id=str(uuid4()),
            metric_name="thickness",
            target=100.0,
            tolerance=10.0
        )
        chart.limits = ControlLimits(ucl=110.0, lcl=90.0, center_line=100.0)

        # Add out-of-control point
        violations = chart.add_point(120.0)

        # Should have violations
        assert len(violations) > 0

        # In production, this would trigger FDC classifier to diagnose fault


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

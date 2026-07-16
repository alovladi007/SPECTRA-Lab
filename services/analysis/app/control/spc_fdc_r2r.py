"""
CVD Platform - SPC/FDC/R2R Control System
Statistical Process Control, Fault Detection & Classification, and Run-to-Run Control
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import logging
import math

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


# ============================================================================
# SPC Control Charts
# ============================================================================


class ControlChartType(str, Enum):
    """SPC control chart types"""

    XBAR = "xbar"  # X-bar chart
    INDIVIDUALS = "individuals"  # I-chart
    EWMA = "ewma"  # Exponentially Weighted Moving Average
    CUSUM = "cusum"  # Cumulative Sum
    RANGE = "range"  # R-chart
    STDEV = "stdev"  # S-chart


@dataclass
class ControlLimits:
    """Control chart limits"""

    ucl: float  # Upper Control Limit
    lcl: float  # Lower Control Limit
    center_line: float  # Center line (target or mean)
    usl: Optional[float] = None  # Upper Specification Limit
    lsl: Optional[float] = None  # Lower Specification Limit

    def is_in_control(self, value: float) -> bool:
        """Inside the CONTROL limits (voice of the process)."""
        return self.lcl <= value <= self.ucl

    def is_in_spec(self, value: float) -> bool:
        """Inside the SPECIFICATION limits (voice of the customer).
        True when no spec limits are defined."""
        if self.usl is not None and value > self.usl:
            return False
        if self.lsl is not None and value < self.lsl:
            return False
        return True


@dataclass
class SPCViolation:
    """SPC rule violation"""

    rule_name: str
    description: str
    severity: str  # 'WARNING', 'ALARM', 'CRITICAL'
    point_indices: List[int]
    timestamp: datetime

    def _label(self) -> str:
        # "rule_1" -> "Rule 1" so both spellings match in substring tests.
        return self.rule_name.replace("rule_", "Rule ").replace("_", " ")

    def __contains__(self, needle: str) -> bool:
        """Substring test so callers can write `"Rule 1" in violation`
        whether they hold the object or its string form (Phase 4.4)."""
        return needle in f"{self._label()} {self.rule_name}: {self.description}"

    def __str__(self) -> str:
        return f"{self._label()}: {self.description}"


class SPCChart:
    """
    Base class for SPC control charts.
    """

    def __init__(
        self,
        chart_type: ControlChartType,
        subgroup_size: int = 1,
        process_id: Optional[str] = None,
        metric_name: Optional[str] = None,
        target: Optional[float] = None,
        tolerance: Optional[float] = None,
    ):
        """
        Initialize SPC chart.

        Args:
            chart_type: Type of control chart
            subgroup_size: Size of subgroups for grouped charts
            process_id / metric_name: streaming-mode identity metadata
            target / tolerance: process target and half-width; used to seed
                provisional limits (target ± tolerance, spec at ±1.5x) so a
                fresh streaming chart can flag gross excursions before
                calculate_limits() has run. (Phase 4.4 streaming API)
        """
        self.chart_type = chart_type
        self.subgroup_size = subgroup_size
        self.limits: Optional[ControlLimits] = None
        self.process_id = process_id
        self.metric_name = metric_name
        self.target = target
        self.tolerance = tolerance
        # Streaming buffer of individually-added points.
        self.data: List[float] = []

    def _effective_limits(self) -> Optional[ControlLimits]:
        """Calculated limits when available, else provisional target-based."""
        if self.limits is not None:
            return self.limits
        if self.target is not None and self.tolerance is not None:
            return ControlLimits(
                ucl=self.target + self.tolerance,
                lcl=self.target - self.tolerance,
                center_line=self.target,
                usl=self.target + 1.5 * self.tolerance,
                lsl=self.target - 1.5 * self.tolerance,
            )
        return None

    def add_point(self, value: float, timestamp: Optional[datetime] = None) -> List[SPCViolation]:
        """Streaming-mode ingestion: append one point, return the violations
        the NEW point participates in (Phase 4.4 streaming API)."""
        self.data.append(float(value))
        limits = self._effective_limits()
        if limits is None:
            return []
        all_violations = self.check_violations(np.asarray(self.data), limits)
        last_idx = len(self.data) - 1
        return [v for v in all_violations if last_idx in v.point_indices]

    def calculate_limits(
        self,
        data: np.ndarray,
        target: Optional[float] = None,
        sigma_multiplier: float = 3.0,
    ) -> ControlLimits:
        """
        Calculate control limits from historical data.

        Args:
            data: Historical data array
            target: Target value (if known)
            sigma_multiplier: Multiplier for control limits (default 3 sigma)

        Returns:
            Control limits
        """
        raise NotImplementedError

    def check_violations(
        self,
        data: np.ndarray,
        limits: Optional[ControlLimits] = None,
    ) -> List[SPCViolation]:
        """
        Check for control chart rule violations.

        Args:
            data: Data points to check
            limits: Control limits

        Returns:
            List of violations
        """
        if limits is None:
            limits = self._effective_limits()
        if limits is None:
            raise ValueError("No control limits available — call calculate_limits() first")
        data = np.asarray(data, dtype=float)
        violations = []

        # Western Electric Rules
        violations.extend(self._check_western_electric_rules(data, limits))

        return violations

    def _check_western_electric_rules(
        self,
        data: np.ndarray,
        limits: ControlLimits,
    ) -> List[SPCViolation]:
        """
        Check Western Electric rules for control charts.

        Rules:
        1. One point beyond 3-sigma
        2. Two out of three consecutive points beyond 2-sigma (same side)
        3. Four out of five consecutive points beyond 1-sigma (same side)
        4. Eight consecutive points on same side of center line
        5. Six consecutive points increasing or decreasing (trend)
        6. Fifteen consecutive points within 1-sigma (stratification)
        7. Fourteen consecutive points alternating up and down
        8. Eight consecutive points beyond 1-sigma (either side)

        Args:
            data: Data array
            limits: Control limits

        Returns:
            List of violations
        """
        violations = []

        center = limits.center_line
        ucl = limits.ucl
        lcl = limits.lcl

        # Calculate sigma
        sigma = (ucl - center) / 3.0

        # Rule 1: One point beyond 3-sigma
        beyond_3sigma = np.where((data > ucl) | (data < lcl))[0]
        if len(beyond_3sigma) > 0:
            violations.append(
                SPCViolation(
                    rule_name="rule_1",
                    description="One or more points beyond 3-sigma limits",
                    severity="CRITICAL",
                    point_indices=beyond_3sigma.tolist(),
                    timestamp=datetime.utcnow(),
                )
            )

        # Rule 2: Two out of three beyond 2-sigma (same side)
        ucl_2sigma = center + 2 * sigma
        lcl_2sigma = center - 2 * sigma

        for i in range(len(data) - 2):
            window = data[i : i + 3]
            beyond_upper = np.sum(window > ucl_2sigma)
            beyond_lower = np.sum(window < lcl_2sigma)

            if beyond_upper >= 2 or beyond_lower >= 2:
                violations.append(
                    SPCViolation(
                        rule_name="rule_2",
                        description="Two out of three consecutive points beyond 2-sigma",
                        severity="ALARM",
                        point_indices=[i, i + 1, i + 2],
                        timestamp=datetime.utcnow(),
                    )
                )

        # Rule 3: Four out of five beyond 1-sigma (same side)
        ucl_1sigma = center + sigma
        lcl_1sigma = center - sigma

        for i in range(len(data) - 4):
            window = data[i : i + 5]
            beyond_upper = np.sum(window > ucl_1sigma)
            beyond_lower = np.sum(window < lcl_1sigma)

            if beyond_upper >= 4 or beyond_lower >= 4:
                violations.append(
                    SPCViolation(
                        rule_name="rule_3",
                        description="Four out of five consecutive points beyond 1-sigma",
                        severity="WARNING",
                        point_indices=list(range(i, i + 5)),
                        timestamp=datetime.utcnow(),
                    )
                )

        # Rule 4: Eight consecutive points on same side of center
        for i in range(len(data) - 7):
            window = data[i : i + 8]
            all_above = np.all(window > center)
            all_below = np.all(window < center)

            if all_above or all_below:
                violations.append(
                    SPCViolation(
                        rule_name="rule_4",
                        description="Eight consecutive points on same side of center line",
                        severity="WARNING",
                        point_indices=list(range(i, i + 8)),
                        timestamp=datetime.utcnow(),
                    )
                )

        # Rule 5: Six consecutive points increasing or decreasing
        for i in range(len(data) - 5):
            window = data[i : i + 6]
            diffs = np.diff(window)

            all_increasing = np.all(diffs > 0)
            all_decreasing = np.all(diffs < 0)

            if all_increasing or all_decreasing:
                violations.append(
                    SPCViolation(
                        rule_name="rule_5",
                        description="Six consecutive points showing trend",
                        severity="WARNING",
                        point_indices=list(range(i, i + 6)),
                        timestamp=datetime.utcnow(),
                    )
                )

        return violations


class IndividualsChart(SPCChart):
    """
    Individuals (I) chart for control of single observations.

    Used when rational subgroups can't be formed — one wafer per run,
    destructive metrology, low-throughput process steps. Sigma is
    estimated from the average moving range:

        sigma_hat = MR_bar / d2,  d2 = 1.128 for n=2 subgroups
        UCL / LCL = mean ± 3 * sigma_hat

    Identification kwargs (process_id, metric_name, target, tolerance)
    are optional metadata for downstream observability and spec-limit
    derivation. They have no effect on the control-limit math unless
    `target` is passed to `calculate_limits` directly.

    NOTE: this class is the production-usable subset. A richer
    streaming-mode API (per-point `add_point`, instance-level history,
    string-formatted violation messages) is specified by the test file
    `tests/unit/test_spc_fdc_r2r.py` but not implemented here — the
    reconciliation between the simpler call-site API used by
    `process_spc.py` (`IndividualsChart()`) and the richer API the test
    file expects is tracked as Phase B1 in the platform roadmap.
    """

    def __init__(
        self,
        process_id: Optional[str] = None,
        metric_name: Optional[str] = None,
        target: Optional[float] = None,
        tolerance: Optional[float] = None,
    ):
        super().__init__(
            ControlChartType.INDIVIDUALS,
            subgroup_size=1,
            process_id=process_id,
            metric_name=metric_name,
            target=target,
            tolerance=tolerance,
        )

    def calculate_limits(
        self,
        data: np.ndarray,
        target: Optional[float] = None,
        sigma_multiplier: float = 3.0,
    ) -> ControlLimits:
        """Compute control limits from historical observations."""
        data = np.asarray(data, dtype=float)
        if len(data) < 2:
            raise ValueError(
                "IndividualsChart requires at least 2 observations to "
                "estimate sigma from the moving range"
            )

        center = float(target) if target is not None else float(np.mean(data))

        # Moving-range estimator of sigma. d2 = 1.128 for n=2 (lag-1 MR).
        mr = np.abs(np.diff(data))
        sigma_est = float(np.mean(mr)) / 1.128

        ucl = center + sigma_multiplier * sigma_est
        lcl = center - sigma_multiplier * sigma_est

        # Spec limits from `target` + `tolerance` metadata if provided.
        usl: Optional[float] = None
        lsl: Optional[float] = None
        if self.target is not None and self.tolerance is not None:
            usl = self.target + self.tolerance
            lsl = self.target - self.tolerance

        self.limits = ControlLimits(ucl=ucl, lcl=lcl, center_line=center, usl=usl, lsl=lsl)
        return self.limits


class XBarChart(SPCChart):
    """X-bar control chart for grouped data"""

    def __init__(self, subgroup_size: int = 5, **kwargs):
        super().__init__(ControlChartType.XBAR, subgroup_size, **kwargs)

    def calculate_limits(
        self,
        data: np.ndarray,
        target: Optional[float] = None,
        sigma_multiplier: float = 3.0,
    ) -> ControlLimits:
        """Calculate X-bar chart limits"""

        # Reshape data into subgroups
        n_subgroups = len(data) // self.subgroup_size
        data_reshaped = data[: n_subgroups * self.subgroup_size].reshape(
            n_subgroups, self.subgroup_size
        )

        # Calculate subgroup means and ranges
        means = np.mean(data_reshaped, axis=1)
        ranges = np.ptp(data_reshaped, axis=1)

        # Grand mean
        grand_mean = np.mean(means) if target is None else target

        # Average range
        r_bar = np.mean(ranges)

        # Control chart constants (for n=5, A2=0.577)
        # For other n, use lookup table or formula
        control_chart_constants = {
            2: 1.880,
            3: 1.023,
            4: 0.729,
            5: 0.577,
            6: 0.483,
            7: 0.419,
            8: 0.373,
            9: 0.337,
            10: 0.308,
        }

        A2 = control_chart_constants.get(self.subgroup_size, 0.577)

        # Calculate limits
        ucl = grand_mean + A2 * r_bar
        lcl = grand_mean - A2 * r_bar

        self.limits = ControlLimits(
            ucl=ucl,
            lcl=lcl,
            center_line=grand_mean,
        )

        return self.limits


class EWMAChart(SPCChart):
    """Exponentially Weighted Moving Average chart"""

    def __init__(self, lambda_param: float = 0.2, **kwargs):
        """
        Initialize EWMA chart.

        Args:
            lambda_param: Smoothing parameter (0 < λ ≤ 1)
        """
        super().__init__(ControlChartType.EWMA, **kwargs)
        # Streaming EWMA statistic values (Phase 4.4).
        self.ewma_values: List[float] = []
        self.lambda_param = lambda_param

    def add_point(self, value: float, timestamp: Optional[datetime] = None) -> List[SPCViolation]:
        """Streaming EWMA: blend the new observation into the statistic and
        flag when the STATISTIC crosses the control limits (Phase 4.4)."""
        self.data.append(float(value))
        limits = self._effective_limits()
        center = (
            limits.center_line
            if limits is not None
            else (self.target if self.target is not None else float(value))
        )
        prev = self.ewma_values[-1] if self.ewma_values else center
        z = self.lambda_param * float(value) + (1 - self.lambda_param) * prev
        self.ewma_values.append(z)
        if limits is None:
            return []
        if z > limits.ucl or z < limits.lcl:
            return [
                SPCViolation(
                    rule_name="rule_1",
                    description=f"EWMA statistic {z:.4g} beyond control limits",
                    severity="ALARM",
                    point_indices=[len(self.data) - 1],
                    timestamp=timestamp or datetime.utcnow(),
                )
            ]
        return []

    def calculate_ewma(self, data: np.ndarray) -> np.ndarray:
        """
        Calculate EWMA values.

        z_i = λx_i + (1-λ)z_{i-1}

        Args:
            data: Input data

        Returns:
            EWMA values
        """
        ewma = np.zeros(len(data))
        ewma[0] = data[0]

        for i in range(1, len(data)):
            ewma[i] = self.lambda_param * data[i] + (1 - self.lambda_param) * ewma[i - 1]

        return ewma

    def calculate_limits(
        self,
        data: np.ndarray,
        target: Optional[float] = None,
        sigma_multiplier: float = 3.0,
    ) -> ControlLimits:
        """Calculate EWMA chart limits"""

        # Calculate process mean and std dev
        center = np.mean(data) if target is None else target
        sigma = np.std(data, ddof=1)

        # EWMA control limits
        # UCL = μ + L·σ·√(λ/(2-λ))
        # LCL = μ - L·σ·√(λ/(2-λ))

        L = sigma_multiplier
        factor = math.sqrt(self.lambda_param / (2 - self.lambda_param))

        ucl = center + L * sigma * factor
        lcl = center - L * sigma * factor

        self.limits = ControlLimits(
            ucl=ucl,
            lcl=lcl,
            center_line=center,
        )

        return self.limits


class CUSUMChart(SPCChart):
    """Cumulative Sum control chart"""

    def __init__(self, k: float = 0.5, h: float = 5.0, **kwargs):
        """
        Initialize CUSUM chart.

        Args:
            k: Reference value (typically 0.5 * process shift)
            h: Decision interval (typically 4-5)
        """
        super().__init__(ControlChartType.CUSUM, **kwargs)
        # Streaming CUSUM accumulators (Phase 4.4).
        self.cusum_pos: List[float] = []
        self.cusum_neg: List[float] = []
        self.k = k
        self.h = h

    def add_point(self, value: float, timestamp: Optional[datetime] = None) -> List[SPCViolation]:
        """Streaming tabular CUSUM: accumulate one-sided sums of the
        standardized deviation and flag when either exceeds h (Phase 4.4)."""
        self.data.append(float(value))
        limits = self._effective_limits()
        center = (
            limits.center_line
            if limits is not None
            else (self.target if self.target is not None else float(self.data[0]))
        )
        sigma = (limits.ucl - limits.center_line) / 3.0 if limits is not None else 1.0
        sigma = sigma or 1.0
        z = (float(value) - center) / sigma
        s_pos = max(0.0, (self.cusum_pos[-1] if self.cusum_pos else 0.0) + z - self.k)
        s_neg = max(0.0, (self.cusum_neg[-1] if self.cusum_neg else 0.0) - z - self.k)
        self.cusum_pos.append(s_pos)
        self.cusum_neg.append(s_neg)
        if s_pos > self.h or s_neg > self.h:
            side = "upward" if s_pos > self.h else "downward"
            return [
                SPCViolation(
                    rule_name="cusum",
                    description=f"CUSUM {side} shift detected (S={max(s_pos, s_neg):.3g} > h={self.h})",
                    severity="ALARM",
                    point_indices=[len(self.data) - 1],
                    timestamp=timestamp or datetime.utcnow(),
                )
            ]
        return []

    def calculate_cusum(
        self,
        data: np.ndarray,
        target: float,
        sigma: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate CUSUM statistics.

        C+ = max(0, x_i - (μ + kσ) + C+_{i-1})
        C- = max(0, (μ - kσ) - x_i + C-_{i-1})

        Args:
            data: Input data
            target: Target mean
            sigma: Process standard deviation

        Returns:
            (C_plus, C_minus) arrays
        """
        n = len(data)
        C_plus = np.zeros(n)
        C_minus = np.zeros(n)

        for i in range(n):
            if i == 0:
                C_plus[i] = max(0, data[i] - (target + self.k * sigma))
                C_minus[i] = max(0, (target - self.k * sigma) - data[i])
            else:
                C_plus[i] = max(0, data[i] - (target + self.k * sigma) + C_plus[i - 1])
                C_minus[i] = max(0, (target - self.k * sigma) - data[i] + C_minus[i - 1])

        return C_plus, C_minus

    def calculate_limits(
        self,
        data: np.ndarray,
        target: Optional[float] = None,
        sigma_multiplier: float = 3.0,
    ) -> ControlLimits:
        """Calculate CUSUM chart limits"""

        center = np.mean(data) if target is None else target
        sigma = np.std(data, ddof=1)

        # CUSUM decision limit
        H = self.h * sigma

        self.limits = ControlLimits(
            ucl=H,
            lcl=0,
            center_line=0,
        )

        return self.limits


# ============================================================================
# Process Capability Analysis
# ============================================================================


class ProcessCapability:
    """Process capability indices (Cp, Cpk, Pp, Ppk)"""

    @staticmethod
    def calculate_cp(
        data: np.ndarray,
        usl: float,
        lsl: float,
    ) -> float:
        """
        Calculate Cp (Process Capability).

        Cp = (USL - LSL) / (6σ)

        Args:
            data: Process data
            usl: Upper Specification Limit
            lsl: Lower Specification Limit

        Returns:
            Cp value
        """
        sigma = np.std(data, ddof=1)
        cp = (usl - lsl) / (6 * sigma)
        return cp

    @staticmethod
    def calculate_cpk(
        data: np.ndarray,
        usl: float,
        lsl: float,
    ) -> float:
        """
        Calculate Cpk (Process Capability Index).

        Cpk = min((USL - μ)/(3σ), (μ - LSL)/(3σ))

        Args:
            data: Process data
            usl: Upper Specification Limit
            lsl: Lower Specification Limit

        Returns:
            Cpk value
        """
        mean = np.mean(data)
        sigma = np.std(data, ddof=1)

        cpu = (usl - mean) / (3 * sigma)
        cpl = (mean - lsl) / (3 * sigma)

        cpk = min(cpu, cpl)
        return cpk

    @staticmethod
    def calculate_pp(
        data: np.ndarray,
        usl: float,
        lsl: float,
    ) -> float:
        """
        Calculate Pp (Process Performance).

        Similar to Cp but uses population std dev.

        Args:
            data: Process data
            usl: Upper Specification Limit
            lsl: Lower Specification Limit

        Returns:
            Pp value
        """
        sigma = np.std(data, ddof=0)  # Population std dev
        pp = (usl - lsl) / (6 * sigma)
        return pp

    @staticmethod
    def calculate_ppk(
        data: np.ndarray,
        usl: float,
        lsl: float,
    ) -> float:
        """
        Calculate Ppk (Process Performance Index).

        Args:
            data: Process data
            usl: Upper Specification Limit
            lsl: Lower Specification Limit

        Returns:
            Ppk value
        """
        mean = np.mean(data)
        sigma = np.std(data, ddof=0)  # Population std dev

        ppu = (usl - mean) / (3 * sigma)
        ppl = (mean - lsl) / (3 * sigma)

        ppk = min(ppu, ppl)
        return ppk


# ============================================================================
# Fault Detection & Classification (FDC)
# ============================================================================


class FaultDetector:
    """
    Fault Detection and Classification using statistical methods and ML.
    """

    def __init__(self):
        self.anomaly_detector = None
        self.is_trained = False

    def train(
        self,
        normal_data: np.ndarray,
        contamination: float = 0.1,
    ):
        """
        Train fault detector on normal operation data.

        Args:
            normal_data: Data from normal operation (n_samples, n_features)
            contamination: Expected proportion of outliers
        """
        # Use Isolation Forest for anomaly detection
        self.anomaly_detector = IsolationForest(
            contamination=contamination,
            random_state=42,
        )

        self.anomaly_detector.fit(normal_data)
        self.is_trained = True

        logger.info(f"FaultDetector trained on {len(normal_data)} samples")

    def detect(
        self,
        data: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect faults in new data.

        Args:
            data: New data to check (n_samples, n_features)

        Returns:
            (predictions, anomaly_scores)
            predictions: -1 for anomalies, 1 for normal
            anomaly_scores: Lower scores indicate anomalies
        """
        if not self.is_trained:
            raise RuntimeError("FaultDetector must be trained first")

        predictions = self.anomaly_detector.predict(data)
        scores = self.anomaly_detector.score_samples(data)

        return predictions, scores

    def classify_fault(
        self,
        features: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        Classify fault type using ML-based multi-class classifier.

        Args:
            features: Process features

        Returns:
            Fault classification result with probabilities
        """
        # ML-based fault classification
        # Uses trained Random Forest classifier for fault type prediction

        # Feature order (must match training)
        feature_names = [
            "temperature_deviation",
            "pressure_deviation",
            "flow_deviation",
            "temperature_std",
            "pressure_std",
            "flow_rate_std",
        ]

        # Extract features in correct order
        feature_vector = np.array([features.get(name, 0.0) for name in feature_names]).reshape(
            1, -1
        )

        # Try to use trained ML classifier if available
        try:
            import joblib
            import os

            # Check for trained model
            model_path = "/app/models/fdc_fault_classifier.pkl"
            if os.path.exists(model_path):
                classifier = joblib.load(model_path)

                # Predict fault type
                prediction = classifier.predict(feature_vector)[0]
                probabilities = classifier.predict_proba(feature_vector)[0]

                # Get class names
                fault_types = classifier.classes_
                confidence = float(np.max(probabilities))

                # Get top 3 predictions
                top_indices = np.argsort(probabilities)[-3:][::-1]
                top_predictions = [
                    {"fault_type": fault_types[i], "probability": float(probabilities[i])}
                    for i in top_indices
                ]

                return {
                    "fault_type": prediction,
                    "confidence": confidence,
                    "probabilities": dict(zip(fault_types, probabilities.tolist())),
                    "top_predictions": top_predictions,
                    "features": features,
                    "model": "RandomForestClassifier",
                }

        except Exception:
            # Fallback to rule-based classification if ML model unavailable
            pass

        # Enhanced rule-based classification with severity scoring
        fault_type = "normal"
        confidence = 0.0
        severity_score = 0.0

        # Temperature-related faults
        temp_dev = abs(features.get("temperature_deviation", 0.0))
        if temp_dev > 10:
            fault_type = "temperature_excursion"
            confidence = min(temp_dev / 50, 1.0)
            severity_score = temp_dev / 10

        # Pressure-related faults (higher priority)
        pressure_dev = abs(features.get("pressure_deviation", 0.0))
        if pressure_dev > 20:
            fault_type = "pressure_deviation"
            confidence = min(pressure_dev / 100, 1.0)
            severity_score = max(severity_score, pressure_dev / 20)

        # Flow-related faults
        flow_dev = abs(features.get("flow_deviation", 0.0))
        if flow_dev > 5:
            fault_type = "gas_flow_anomaly"
            confidence = min(flow_dev / 20, 1.0)
            severity_score = max(severity_score, flow_dev / 5)

        # Variability-based faults
        temp_std = features.get("temperature_std", 0.0)
        if temp_std > 5:
            fault_type = "temperature_instability"
            confidence = min(temp_std / 10, 1.0)
            severity_score = max(severity_score, temp_std / 5)

        # Multi-fault detection
        num_faults = sum(
            [
                temp_dev > 10,
                pressure_dev > 20,
                flow_dev > 5,
                temp_std > 5,
            ]
        )

        if num_faults > 1:
            fault_type = "multiple_faults"
            confidence = min(num_faults / 4, 1.0)
            severity_score = min(num_faults * 0.5, 3.0)

        return {
            "fault_type": fault_type,
            "confidence": float(confidence),
            "severity_score": float(severity_score),
            "features": features,
            "model": "rule_based_fallback",
            "num_faults_detected": num_faults,
        }


class FDCClassifier:
    """
    Supervised Fault Detection & Classification.

    Distinct from `FaultDetector` (above) which uses an unsupervised
    IsolationForest for anomaly *detection*. `FDCClassifier` does
    supervised multi-class *classification* of fault types given a
    labelled training set — the typical setup once a lab has
    historical fault data with engineer-assigned root-cause labels.

    Minimum implementation today: sklearn RandomForestClassifier with
    train / predict / predict_proba. Subsequent Phase B work will add
    PCA-based multivariate residual features, per-process model
    registry hookup, online-learning support, and integration with
    the platform's model serving runtime.
    """

    def __init__(
        self,
        process_type: str = "generic",
        model_type: str = "random_forest",
        n_estimators: int = 100,
    ):
        self.process_type = process_type
        self.model_type = model_type
        self.n_estimators = n_estimators
        self._estimator = None
        self.is_trained = False

    def _build_estimator(self):
        if self.model_type == "random_forest":
            from sklearn.ensemble import RandomForestClassifier

            return RandomForestClassifier(n_estimators=self.n_estimators, random_state=42)
        raise ValueError(f"Unsupported FDCClassifier model_type: {self.model_type}")

    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Fit the model and return training-set diagnostic metrics."""
        from sklearn.metrics import accuracy_score, precision_score, recall_score

        X = np.asarray(X)
        y = np.asarray(y)
        self._estimator = self._build_estimator()
        self._estimator.fit(X, y)
        self.is_trained = True
        y_pred = self._estimator.predict(X)
        return {
            "accuracy": float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y, y_pred, average="weighted", zero_division=0)),
            "n_samples": int(len(y)),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained or self._estimator is None:
            raise RuntimeError("FDCClassifier must be trained before predict()")
        return self._estimator.predict(np.asarray(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained or self._estimator is None:
            raise RuntimeError("FDCClassifier must be trained before predict_proba()")
        return self._estimator.predict_proba(np.asarray(X))


# ============================================================================
# Run-to-Run (R2R) Control
# ============================================================================


class R2RController:
    """Base class for Run-to-Run controllers"""

    def __init__(
        self,
        target: float,
        process_id: Optional[str] = None,
        metric_name: Optional[str] = None,
        lambda_ewma: float = 0.3,
        kp: float = 0.8,
    ):
        """
        Initialize R2R controller.

        Args:
            target: Target value for controlled variable
            process_id / metric_name: streaming identity metadata (4.4)
            lambda_ewma: EWMA smoothing for the error filter
            kp: proportional gain applied to the filtered error
        """
        self.target = target
        self.process_id = process_id
        self.metric_name = metric_name
        self.lambda_ewma = lambda_ewma
        self.kp = kp
        self.adjustment = 0.0
        self.error_history: List[float] = []
        self.ewma_history: List[float] = []

    def calculate_adjustment(self, measured_value: float) -> float:
        """Streaming R2R update: EWMA-filter the target error, apply the
        proportional gain, return (and store) the recommended additive
        adjustment. Subclasses override with richer laws. (Phase 4.4)"""
        error = self.target - measured_value
        # Standard zero-seeded EWMA: seeding with the first error itself
        # over-weights it and can hold the adjustment on the wrong side of
        # zero after the error changes sign. (Phase 4.4)
        prev = self.ewma_history[-1] if self.ewma_history else 0.0
        ewma = self.lambda_ewma * error + (1 - self.lambda_ewma) * prev
        self.error_history.append(error)
        self.ewma_history.append(ewma)
        self.adjustment = self.kp * ewma
        return self.adjustment


class EWMAController(R2RController):
    """
    EWMA R2R Controller.
    Uses Exponentially Weighted Moving Average for control.
    """

    def __init__(
        self,
        target: float,
        lambda_ewma: float = 0.3,
        gain: float = 0.8,
    ):
        """
        Initialize EWMA controller.

        Args:
            target: Target value
            lambda_ewma: EWMA smoothing parameter
            gain: Control gain
        """
        super().__init__(target)
        self.lambda_ewma = lambda_ewma
        self.gain = gain
        self.ewma_error = 0.0

    def calculate_adjustment(
        self,
        measured_value: float,
        current_recipe_param: float,
    ) -> float:
        """Calculate EWMA control adjustment"""

        # Calculate error
        error = self.target - measured_value

        # Update EWMA error
        self.ewma_error = self.lambda_ewma * error + (1 - self.lambda_ewma) * self.ewma_error

        # Calculate adjustment
        adjustment = self.gain * self.ewma_error

        # Apply adjustment
        new_param = current_recipe_param + adjustment

        return new_param


class PIDController(R2RController):
    """
    PID R2R Controller.
    Proportional-Integral-Derivative control.
    """

    def __init__(
        self,
        target: float,
        kp: float = 1.0,
        ki: float = 0.1,
        kd: float = 0.05,
    ):
        """
        Initialize PID controller.

        Args:
            target: Target value
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
        """
        super().__init__(target)
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.integral = 0.0
        self.previous_error = 0.0

    def calculate_adjustment(
        self,
        measured_value: float,
        current_recipe_param: float,
    ) -> float:
        """Calculate PID control adjustment"""

        # Calculate error
        error = self.target - measured_value

        # Update integral
        self.integral += error

        # Calculate derivative
        derivative = error - self.previous_error

        # PID formula
        adjustment = self.kp * error + self.ki * self.integral + self.kd * derivative

        # Update previous error
        self.previous_error = error

        # Apply adjustment
        new_param = current_recipe_param + adjustment

        return new_param


class MPCController(R2RController):
    """
    Model Predictive Control for R2R.
    Uses process model to predict optimal control actions.
    """

    def __init__(
        self,
        target: float,
        process_model,
        horizon: int = 5,
    ):
        """
        Initialize MPC controller.

        Args:
            target: Target value
            process_model: Process model function
            horizon: Prediction horizon
        """
        super().__init__(target)
        self.process_model = process_model
        self.horizon = horizon

    def calculate_adjustment(
        self,
        measured_value: float,
        current_recipe_param: float,
    ) -> float:
        """Calculate MPC optimal control action"""

        # Simplified MPC: minimize tracking error over horizon
        def objective(u):
            # u is the control action (adjustment)
            predicted_output = self.process_model(current_recipe_param + u)
            cost = (predicted_output - self.target) ** 2
            return cost

        # Optimize
        result = minimize(
            objective,
            x0=0.0,
            method="SLSQP",
            bounds=[(-50, 50)],  # Constrain adjustment range
        )

        adjustment = result.x[0]
        new_param = current_recipe_param + adjustment

        return new_param


# ============================================================================
# Drift Detection and Compensation
# ============================================================================


class DriftDetector:
    """Detect and compensate for process drift"""

    @staticmethod
    def detect_linear_drift(
        timestamps: np.ndarray,
        values: np.ndarray,
        confidence: float = 0.95,
    ) -> Dict[str, Any]:
        """
        Detect linear drift using linear regression.

        Args:
            timestamps: Time points
            values: Measured values
            confidence: Confidence level for significance

        Returns:
            Drift detection result
        """
        # Normalize timestamps
        t = (timestamps - timestamps[0]) / 3600.0  # Convert to hours

        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(t, values)

        # Check significance
        is_significant = p_value < (1 - confidence)

        # Calculate drift rate (per hour)
        drift_rate = slope

        return {
            "is_drifting": is_significant,
            "drift_rate_per_hour": drift_rate,
            "r_squared": r_value**2,
            "p_value": p_value,
            "slope": slope,
            "intercept": intercept,
        }

    @staticmethod
    def compensate_drift(
        current_param: float,
        drift_rate: float,
        time_elapsed_hours: float,
    ) -> float:
        """
        Compensate for detected drift.

        Args:
            current_param: Current parameter value
            drift_rate: Detected drift rate (per hour)
            time_elapsed_hours: Time since last calibration

        Returns:
            Compensated parameter value
        """
        compensation = -drift_rate * time_elapsed_hours
        compensated_param = current_param + compensation

        return compensated_param


# ============================================================================
# Adaptive SPC Limits
# ============================================================================


@dataclass
class AdaptiveLimitHistory:
    """Record of adaptive limit adjustment"""

    timestamp: datetime
    old_limits: ControlLimits
    new_limits: ControlLimits
    reason: str
    drift_info: Optional[Dict[str, Any]] = None


class AdaptiveSPCController:
    """
    Adaptive SPC controller that automatically adjusts control limits
    based on process drift and statistical significance testing.

    Features:
    - Moving window limit calculation
    - Drift detection and compensation
    - Automatic limit recalculation
    - Audit trail of limit changes
    - Configurable adaptation triggers
    """

    def __init__(
        self,
        spc_chart: SPCChart,
        window_size: int = 30,
        min_samples_for_update: int = 20,
        drift_confidence: float = 0.95,
        adaptation_threshold: float = 0.7,
    ):
        """
        Initialize adaptive SPC controller.

        Args:
            spc_chart: Underlying SPC chart
            window_size: Size of moving window for limit calculation
            min_samples_for_update: Minimum samples before updating limits
            drift_confidence: Confidence level for drift detection
            adaptation_threshold: Threshold for triggering limit update (R² value)
        """
        self.spc_chart = spc_chart
        self.window_size = window_size
        self.min_samples_for_update = min_samples_for_update
        self.drift_confidence = drift_confidence
        self.adaptation_threshold = adaptation_threshold

        self.data_history: List[float] = []
        self.timestamp_history: List[datetime] = []
        self.limit_history: List[AdaptiveLimitHistory] = []

        # Seed from the chart when it already has limits — otherwise the
        # first add_datapoint would "initialize" (report should_update=True)
        # on perfectly stable data. (Phase 4.4)
        self.current_limits: Optional[ControlLimits] = getattr(spc_chart, "limits", None)
        self.limits_last_updated: Optional[datetime] = None

    def add_datapoint(
        self,
        value: float,
        timestamp: Optional[datetime] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Add new datapoint and check if limits need updating.

        Args:
            value: New measurement value
            timestamp: Timestamp of measurement (default: now)

        Returns:
            Tuple of (limits_updated, drift_info)
        """
        if timestamp is None:
            timestamp = datetime.utcnow()

        # Add to history
        self.data_history.append(value)
        self.timestamp_history.append(timestamp)

        # Trim to window size
        if len(self.data_history) > self.window_size:
            self.data_history = self.data_history[-self.window_size :]
            self.timestamp_history = self.timestamp_history[-self.window_size :]

        # Check if we should update limits
        should_update, drift_info = self._should_update_limits()

        if should_update:
            self._update_limits(drift_info)
            return True, drift_info

        return False, None

    def _should_update_limits(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Determine if limits should be updated based on drift detection.

        Returns:
            Tuple of (should_update, drift_info)
        """
        # Need minimum samples
        if len(self.data_history) < self.min_samples_for_update:
            return False, None

        # If no limits set yet, initialize
        if self.current_limits is None:
            return True, None

        # Check for drift
        timestamps_array = np.array(
            [(ts - self.timestamp_history[0]).total_seconds() for ts in self.timestamp_history]
        )
        values_array = np.array(self.data_history)

        drift_info = DriftDetector.detect_linear_drift(
            timestamps_array,
            values_array,
            confidence=self.drift_confidence,
        )

        # Update if significant drift detected
        if drift_info["is_drifting"] and drift_info["r_squared"] > self.adaptation_threshold:
            logger.info(
                f"Significant drift detected: rate={drift_info['drift_rate_per_hour']:.4f}/hr, "
                f"R²={drift_info['r_squared']:.3f}"
            )
            return True, drift_info

        return False, None

    def _update_limits(self, drift_info: Optional[Dict[str, Any]] = None):
        """
        Recalculate and update control limits using recent data window.

        Args:
            drift_info: Drift detection information
        """
        old_limits = self.current_limits

        if len(self.data_history) >= 2:
            # Calculate new limits from windowed data
            data_array = np.array(self.data_history)
            new_limits = self.spc_chart.calculate_limits(data_array)
        elif old_limits is not None:
            # No window yet (e.g. forced update on detected drift): recenter
            # the existing limits along the drift slope. (Phase 4.4)
            shift = float(drift_info.get("slope", 0.0)) * self.window_size if drift_info else 0.0
            new_limits = ControlLimits(
                ucl=old_limits.ucl + shift,
                lcl=old_limits.lcl + shift,
                center_line=old_limits.center_line + shift,
                usl=old_limits.usl,
                lsl=old_limits.lsl,
            )
        else:
            raise ValueError("Cannot update limits without data or existing limits")

        # Store in history
        if old_limits is not None:
            reason = "drift_detected" if drift_info else "initial_calculation"
            history_entry = AdaptiveLimitHistory(
                timestamp=datetime.utcnow(),
                old_limits=old_limits,
                new_limits=new_limits,
                reason=reason,
                drift_info=drift_info,
            )
            self.limit_history.append(history_entry)

            logger.info(
                f"Adaptive SPC limits updated: "
                f"UCL: {old_limits.ucl:.3f} → {new_limits.ucl:.3f}, "
                f"CL: {old_limits.center_line:.3f} → {new_limits.center_line:.3f}, "
                f"LCL: {old_limits.lcl:.3f} → {new_limits.lcl:.3f}"
            )

        # Update current limits
        self.current_limits = new_limits
        self.limits_last_updated = datetime.utcnow()

        # Update the underlying SPC chart
        self.spc_chart.limits = new_limits

    def get_current_limits(self) -> Optional[ControlLimits]:
        """Get current control limits"""
        return self.current_limits

    def get_limit_history(self) -> List[AdaptiveLimitHistory]:
        """Get history of limit adjustments"""
        return self.limit_history

    def force_update(self):
        """Force immediate limit recalculation"""
        if len(self.data_history) >= self.min_samples_for_update:
            self._update_limits()
            logger.info("Forced adaptive SPC limit update")
        else:
            logger.warning(
                f"Cannot force update: insufficient data "
                f"({len(self.data_history)}/{self.min_samples_for_update})"
            )

    def reset(self):
        """Reset adaptive controller and history"""
        self.data_history = []
        self.timestamp_history = []
        self.current_limits = None
        self.limits_last_updated = None
        logger.info("Adaptive SPC controller reset")

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get current statistics and status.

        Returns:
            Dictionary with controller statistics
        """
        if len(self.data_history) == 0:
            return {"status": "no_data"}

        data_array = np.array(self.data_history)

        stats_dict = {
            "status": "active",
            "window_size": self.window_size,
            "current_data_points": len(self.data_history),
            "data_mean": float(np.mean(data_array)),
            "data_std": float(np.std(data_array)),
            "data_min": float(np.min(data_array)),
            "data_max": float(np.max(data_array)),
            "limits_updated_count": len(self.limit_history),
            "limits_last_updated": (
                self.limits_last_updated.isoformat() if self.limits_last_updated else None
            ),
        }

        if self.current_limits:
            stats_dict["current_limits"] = {
                "ucl": self.current_limits.ucl,
                "center_line": self.current_limits.center_line,
                "lcl": self.current_limits.lcl,
            }

        return stats_dict

"""
SPECTRA Core Statistical Process Control (SPC) Engine
Implements control charts and Western Electric rules
"""

from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from scipy import stats


@dataclass
class SPCLimits:
    """SPC control limits for a metric"""

    center_line: float
    ucl: float  # Upper Control Limit
    lcl: float  # Lower Control Limit
    usl: Optional[float] = None  # Upper Specification Limit
    lsl: Optional[float] = None  # Lower Specification Limit
    warning_high: Optional[float] = None
    warning_low: Optional[float] = None


@dataclass
class SPCViolation:
    """Represents an SPC rule violation"""

    index: int
    value: float
    rule: str
    severity: str  # 'critical', 'warning'
    description: str


class SPCEngine:
    """
    Statistical Process Control engine implementing control charts
    and Western Electric rules.
    """

    @staticmethod
    def calculate_control_limits(
        data: List[float], target: Optional[float] = None, sigma_multiplier: float = 3.0
    ) -> SPCLimits:
        """
        Calculate control limits from historical data.

        Args:
            data: List of historical metric values
            target: Optional target value (uses mean if not provided)
            sigma_multiplier: Multiplier for standard deviation (default 3.0 for 3-sigma)

        Returns:
            SPCLimits object with calculated limits
        """
        data_array = np.array(data)
        mean_val = float(np.mean(data_array))
        std_val = float(np.std(data_array, ddof=1))

        cl = target if target is not None else mean_val
        ucl = cl + sigma_multiplier * std_val
        lcl = cl - sigma_multiplier * std_val

        # Calculate warning limits (2 sigma)
        warning_multiplier = 2.0
        warning_high = cl + warning_multiplier * std_val
        warning_low = cl - warning_multiplier * std_val

        return SPCLimits(
            center_line=cl, ucl=ucl, lcl=lcl, warning_high=warning_high, warning_low=warning_low
        )

    @staticmethod
    def check_western_electric_rules(values: List[float], limits: SPCLimits) -> List[SPCViolation]:
        """
        Check Western Electric rules for control chart violations.

        Implements:
        - Rule 1: One point beyond 3σ (UCL/LCL)
        - Rule 2: Two out of three consecutive points beyond 2σ (same side)
        - Rule 3: Four out of five consecutive points beyond 1σ (same side)
        - Rule 4: Eight consecutive points on one side of center line

        Args:
            values: List of metric values
            limits: SPC limits

        Returns:
            List of SPCViolation objects
        """
        violations = []
        n = len(values)

        if n == 0:
            return violations

        # Calculate 1-sigma limits for rules 3
        one_sigma = (limits.ucl - limits.center_line) / 3.0
        one_sigma_high = limits.center_line + one_sigma
        one_sigma_low = limits.center_line - one_sigma

        for i in range(n):
            val = values[i]

            # Rule 1: Point beyond UCL or LCL
            if val > limits.ucl:
                violations.append(
                    SPCViolation(
                        index=i,
                        value=val,
                        rule="Rule 1",
                        severity="critical",
                        description=f"Point {i} ({val:.2f}) exceeds UCL ({limits.ucl:.2f})",
                    )
                )
            elif val < limits.lcl:
                violations.append(
                    SPCViolation(
                        index=i,
                        value=val,
                        rule="Rule 1",
                        severity="critical",
                        description=f"Point {i} ({val:.2f}) below LCL ({limits.lcl:.2f})",
                    )
                )

            # Rule 2: 2 out of 3 consecutive points beyond 2-sigma (warning limits)
            if i >= 2:
                recent_3 = values[i - 2 : i + 1]
                high_warnings = sum(1 for v in recent_3 if v > limits.warning_high)
                low_warnings = sum(1 for v in recent_3 if v < limits.warning_low)

                if high_warnings >= 2:
                    violations.append(
                        SPCViolation(
                            index=i,
                            value=val,
                            rule="Rule 2",
                            severity="warning",
                            description=f"2 of 3 points beyond warning high limit (points {i-2} to {i})",
                        )
                    )
                elif low_warnings >= 2:
                    violations.append(
                        SPCViolation(
                            index=i,
                            value=val,
                            rule="Rule 2",
                            severity="warning",
                            description=f"2 of 3 points beyond warning low limit (points {i-2} to {i})",
                        )
                    )

            # Rule 3: 4 out of 5 consecutive points beyond 1-sigma
            if i >= 4:
                recent_5 = values[i - 4 : i + 1]
                high_1sigma = sum(1 for v in recent_5 if v > one_sigma_high)
                low_1sigma = sum(1 for v in recent_5 if v < one_sigma_low)

                if high_1sigma >= 4:
                    violations.append(
                        SPCViolation(
                            index=i,
                            value=val,
                            rule="Rule 3",
                            severity="warning",
                            description=f"4 of 5 points beyond 1-sigma high (points {i-4} to {i})",
                        )
                    )
                elif low_1sigma >= 4:
                    violations.append(
                        SPCViolation(
                            index=i,
                            value=val,
                            rule="Rule 3",
                            severity="warning",
                            description=f"4 of 5 points beyond 1-sigma low (points {i-4} to {i})",
                        )
                    )

            # Rule 4: 8 consecutive points on same side of center line
            if i >= 7:
                recent_8 = values[i - 7 : i + 1]
                all_above = all(v > limits.center_line for v in recent_8)
                all_below = all(v < limits.center_line for v in recent_8)

                if all_above or all_below:
                    side = "above" if all_above else "below"
                    violations.append(
                        SPCViolation(
                            index=i,
                            value=val,
                            rule="Rule 4",
                            severity="warning",
                            description=f"8 consecutive points {side} center line (points {i-7} to {i})",
                        )
                    )

        return violations

    @staticmethod
    def calculate_cpk(
        values: List[float], usl: float, lsl: float, target: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Calculate process capability indices Cp and Cpk.

        Args:
            values: List of process values
            usl: Upper Specification Limit
            lsl: Lower Specification Limit
            target: Optional target value (uses mean if not provided)

        Returns:
            Dictionary with cp, cpk, cpu, cpl
        """
        data_array = np.array(values)
        mean_val = float(np.mean(data_array))
        std_val = float(np.std(data_array, ddof=1))

        if std_val == 0:
            return {
                "cp": float("inf"),
                "cpk": float("inf"),
                "cpu": float("inf"),
                "cpl": float("inf"),
            }

        # Cp: Process capability (ignoring centering)
        cp = (usl - lsl) / (6 * std_val)

        # Cpk: Process capability (accounting for centering)
        cpu = (usl - mean_val) / (3 * std_val)
        cpl = (mean_val - lsl) / (3 * std_val)
        cpk = min(cpu, cpl)

        return {"cp": cp, "cpk": cpk, "cpu": cpu, "cpl": cpl, "mean": mean_val, "std": std_val}

    @staticmethod
    def detect_drift(
        values: List[float], window_size: int = 20, significance: float = 0.05
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Detect drift in process using linear regression on moving window.

        Args:
            values: List of process values
            window_size: Window size for drift detection
            significance: P-value threshold for significance

        Returns:
            Tuple of (is_drifting, drift_info)
        """
        if len(values) < window_size:
            return False, {"reason": "insufficient_data", "n_points": len(values)}

        # Take last window_size points
        recent = values[-window_size:]
        x = np.arange(len(recent))
        y = np.array(recent)

        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        is_drifting = p_value < significance and abs(r_value) > 0.3

        drift_info = {
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_value**2),
            "p_value": float(p_value),
            "std_err": float(std_err),
            "direction": "increasing" if slope > 0 else "decreasing",
            "window_size": window_size,
            "is_significant": p_value < significance,
        }

        return is_drifting, drift_info

"""
PVD Module - Configuration
Default SPC configs and module settings
"""

from typing import Dict, Any, Optional
import json
import os
from pathlib import Path

# ============================================================================
# Default SPC Configurations
# ============================================================================

DEFAULT_SPC_CONFIGS = {
    "thickness_nm": {
        "target_offset_percent": 0.0,  # % from nominal
        "tolerance_percent": 3.0,  # ±3% from target (UCL/LCL)
        "warning_percent": 2.0,  # ±2% warning limits
        "window_size": 50,
        "ruleset": "western_electric_basic",
    },
    "uniformity_percent": {
        "target": 2.0,  # Target uniformity of 2%
        "ucl": 5.0,  # Upper control limit of 5%
        "lcl": 0.0,  # Can't be negative
        "warning_high": 4.0,
        "window_size": 50,
        "ruleset": "western_electric_basic",
    },
    "sheet_res_ohm_per_sq": {
        "target_offset_percent": 0.0,
        "tolerance_percent": 5.0,  # ±5% typical for Rs
        "warning_percent": 3.0,
        "window_size": 50,
        "ruleset": "western_electric_basic",
    },
    "stress_mpa": {
        "target": 0.0,  # Ideally zero stress
        "ucl": 300.0,  # Tensile stress limit
        "lcl": -300.0,  # Compressive stress limit
        "warning_high": 200.0,
        "warning_low": -200.0,
        "window_size": 50,
        "ruleset": "western_electric_basic",
    },
    "deposition_rate_nm_per_min": {
        "target_offset_percent": 0.0,
        "tolerance_percent": 10.0,  # ±10% from nominal rate
        "warning_percent": 7.0,
        "window_size": 50,
        "ruleset": "western_electric_basic",
    },
    "defect_density_per_cm2": {
        "target": 0.0,
        "ucl": 10.0,  # Max 10 defects/cm²
        "lcl": 0.0,
        "warning_high": 5.0,
        "window_size": 50,
        "ruleset": "western_electric_basic",
    },
}


# ============================================================================
# Stress Classification Thresholds
# ============================================================================

STRESS_CLASSIFICATION_THRESHOLDS = {
    "near_neutral_range_mpa": 100.0,  # ±100 MPa considered near-neutral
    "high_tensile_threshold_mpa": 300.0,  # > 300 MPa is high tensile
    "high_compressive_threshold_mpa": -300.0,  # < -300 MPa is high compressive
}


# ============================================================================
# Adhesion Configuration
# ============================================================================

ADHESION_CONFIG = {
    "minimum_pull_strength_n_per_cm": 50.0,  # Minimum acceptable peel strength
    "typical_good_strength_n_per_cm": 100.0,  # Typical good adhesion value
}


# ============================================================================
# Fault Classifier Configuration
# ============================================================================

FAULT_CLASSIFIER_CONFIG = {
    "model_path": "spectra/modules/pvd/models/pvd_fault_classifier.joblib",
    "feature_list": [
        "avg_power_w",
        "avg_pressure_mtorr",
        "avg_argon_flow_sccm",
        "avg_reactive_flow_sccm",
        "avg_bias_v",
        "substrate_temp_c",
        "total_dep_time_s",
        "deposition_rate_nm_per_min",
        "thickness_error_percent",
        "uniformity_percent",
        "abs_stress_mpa",
        "defect_density_per_cm2",
    ],
    "random_forest_params": {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
    },
    "test_split": 0.2,
    "fault_probability_threshold": 0.5,
}


# ============================================================================
# Ingestion Configuration
# ============================================================================

INGESTION_CONFIG = {
    "date_formats": [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%m/%d/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    ],
    "max_batch_size": 1000,
    "encoding": "utf-8",
}


# ============================================================================
# Configuration Management Functions
# ============================================================================


def get_spc_config_for_metric(metric_name: str) -> Dict[str, Any]:
    """
    Get default SPC configuration for a metric.

    Args:
        metric_name: Name of the metric (e.g., "thickness_nm")

    Returns:
        Dictionary with SPC configuration parameters
    """
    return DEFAULT_SPC_CONFIGS.get(
        metric_name,
        {
            "target_offset_percent": 0.0,
            "tolerance_percent": 5.0,
            "warning_percent": 3.0,
            "window_size": 50,
            "ruleset": "western_electric_basic",
        },
    )


def load_spc_overrides(override_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load SPC configuration overrides from JSON file.

    Args:
        override_path: Path to JSON file with overrides

    Returns:
        Dictionary with override configurations
    """
    if override_path is None:
        # Check for default override file in project root
        default_path = Path("pvd_spc_overrides.json")
        if not default_path.exists():
            return {}
        override_path = str(default_path)

    try:
        with open(override_path, "r") as f:
            overrides = json.load(f)
        return overrides
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Warning: Could not load SPC overrides from {override_path}: {e}")
        return {}


def apply_spc_overrides(base_config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply override values to base SPC configuration.

    Args:
        base_config: Base configuration dictionary
        overrides: Override values

    Returns:
        Merged configuration dictionary
    """
    merged = base_config.copy()
    merged.update(overrides)
    return merged


def calculate_spc_limits_from_config(
    config: Dict[str, Any], nominal_value: float
) -> Dict[str, float]:
    """
    Calculate actual SPC limits from percentage-based config.

    Args:
        config: SPC configuration dictionary
        nominal_value: Nominal/target value for the metric

    Returns:
        Dictionary with calculated limits (target, ucl, lcl, warning_high, warning_low)
    """
    if "target" in config:
        # Absolute limits specified
        return {
            "target": config["target"],
            "ucl": config.get("ucl", nominal_value),
            "lcl": config.get("lcl", nominal_value),
            "warning_high": config.get("warning_high"),
            "warning_low": config.get("warning_low"),
        }

    # Calculate from percentages
    target_offset = config.get("target_offset_percent", 0.0)
    tolerance_pct = config.get("tolerance_percent", 5.0)
    warning_pct = config.get("warning_percent", 3.0)

    target = nominal_value * (1.0 + target_offset / 100.0)
    ucl = target * (1.0 + tolerance_pct / 100.0)
    lcl = target * (1.0 - tolerance_pct / 100.0)
    warning_high = target * (1.0 + warning_pct / 100.0)
    warning_low = target * (1.0 - warning_pct / 100.0)

    return {
        "target": target,
        "ucl": ucl,
        "lcl": lcl,
        "warning_high": warning_high,
        "warning_low": warning_low,
    }


def get_stress_classification(stress_mpa: float) -> str:
    """
    Classify film stress into categories.

    Args:
        stress_mpa: Stress value in MPa (positive = tensile, negative = compressive)

    Returns:
        Classification string: "tensile", "compressive", or "near_neutral"
    """
    neutral_range = STRESS_CLASSIFICATION_THRESHOLDS["near_neutral_range_mpa"]
    high_tensile = STRESS_CLASSIFICATION_THRESHOLDS["high_tensile_threshold_mpa"]
    high_compressive = STRESS_CLASSIFICATION_THRESHOLDS["high_compressive_threshold_mpa"]

    if abs(stress_mpa) <= neutral_range:
        return "near_neutral"
    elif stress_mpa > 0:
        return "high_tensile" if stress_mpa > high_tensile else "tensile"
    else:
        return "high_compressive" if stress_mpa < high_compressive else "compressive"


# ============================================================================
# Module Paths
# ============================================================================


def get_model_directory() -> Path:
    """Get directory for storing ML models"""
    model_dir = Path("spectra/modules/pvd/models")
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


def get_example_directory() -> Path:
    """Get directory for example data files"""
    return Path("spectra/modules/pvd/examples")

"""
CMP Module - Configuration
Default SPC configurations, process thresholds, and module settings
"""
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# Directory Paths
# ============================================================================

def get_cmp_module_root() -> Path:
    """Get CMP module root directory"""
    return Path(__file__).parent


def get_examples_directory() -> Path:
    """Get examples directory path"""
    return get_cmp_module_root() / "examples"


def get_models_directory() -> Path:
    """Get trained models directory path"""
    models_dir = get_cmp_module_root() / "models"
    models_dir.mkdir(exist_ok=True)
    return models_dir


def get_fdc_data_directory() -> Path:
    """Get FDC data storage directory"""
    fdc_dir = get_cmp_module_root() / "fdc_data"
    fdc_dir.mkdir(exist_ok=True)
    return fdc_dir


# ============================================================================
# Layer-Specific Process Targets & Tolerances
# ============================================================================

LAYER_PROCESS_TARGETS = {
    "ILD": {
        "target_removal_nm": 500.0,
        "tolerance_removal_percent": 5.0,  # ±5%
        "max_wiwnu_percent": 3.0,
        "max_dishing_nm": 50.0,
        "max_erosion_nm": 40.0,
        "max_defects_per_cm2": 0.5,
        "typical_pressure_psi": 3.0,
        "typical_platen_speed_rpm": 60,
        "typical_slurry_flow_sccm": 150,
    },
    "STI": {
        "target_removal_nm": 400.0,
        "tolerance_removal_percent": 6.0,
        "max_wiwnu_percent": 4.0,
        "max_dishing_nm": 80.0,
        "max_erosion_nm": 60.0,
        "max_defects_per_cm2": 0.3,
        "typical_pressure_psi": 3.5,
        "typical_platen_speed_rpm": 55,
        "typical_slurry_flow_sccm": 140,
    },
    "PMD": {
        "target_removal_nm": 600.0,
        "tolerance_removal_percent": 5.0,
        "max_wiwnu_percent": 3.5,
        "max_dishing_nm": 45.0,
        "max_erosion_nm": 35.0,
        "max_defects_per_cm2": 0.4,
        "typical_pressure_psi": 2.8,
        "typical_platen_speed_rpm": 65,
        "typical_slurry_flow_sccm": 160,
    },
    "IMD": {
        "target_removal_nm": 550.0,
        "tolerance_removal_percent": 5.0,
        "max_wiwnu_percent": 3.0,
        "max_dishing_nm": 40.0,
        "max_erosion_nm": 30.0,
        "max_defects_per_cm2": 0.3,
        "typical_pressure_psi": 2.5,
        "typical_platen_speed_rpm": 70,
        "typical_slurry_flow_sccm": 155,
    },
    "Cu_bulk": {
        "target_removal_nm": 800.0,
        "tolerance_removal_percent": 7.0,
        "max_wiwnu_percent": 4.5,
        "max_dishing_nm": 100.0,
        "max_erosion_nm": 80.0,
        "max_defects_per_cm2": 0.2,
        "typical_pressure_psi": 4.0,
        "typical_platen_speed_rpm": 50,
        "typical_slurry_flow_sccm": 180,
    },
    "Cu_barrier": {
        "target_removal_nm": 200.0,
        "tolerance_removal_percent": 8.0,
        "max_wiwnu_percent": 5.0,
        "max_dishing_nm": 30.0,
        "max_erosion_nm": 25.0,
        "max_defects_per_cm2": 0.3,
        "typical_pressure_psi": 2.5,
        "typical_platen_speed_rpm": 75,
        "typical_slurry_flow_sccm": 130,
    },
    "W_bulk": {
        "target_removal_nm": 700.0,
        "tolerance_removal_percent": 6.0,
        "max_wiwnu_percent": 4.0,
        "max_dishing_nm": 90.0,
        "max_erosion_nm": 70.0,
        "max_defects_per_cm2": 0.25,
        "typical_pressure_psi": 3.8,
        "typical_platen_speed_rpm": 55,
        "typical_slurry_flow_sccm": 170,
    },
    "W_barrier": {
        "target_removal_nm": 180.0,
        "tolerance_removal_percent": 8.0,
        "max_wiwnu_percent": 5.5,
        "max_dishing_nm": 25.0,
        "max_erosion_nm": 20.0,
        "max_defects_per_cm2": 0.4,
        "typical_pressure_psi": 2.3,
        "typical_platen_speed_rpm": 80,
        "typical_slurry_flow_sccm": 125,
    },
    "poly": {
        "target_removal_nm": 450.0,
        "tolerance_removal_percent": 6.0,
        "max_wiwnu_percent": 4.5,
        "max_dishing_nm": 60.0,
        "max_erosion_nm": 50.0,
        "max_defects_per_cm2": 0.35,
        "typical_pressure_psi": 3.2,
        "typical_platen_speed_rpm": 60,
        "typical_slurry_flow_sccm": 145,
    }
}


# ============================================================================
# Default SPC Configurations by Metric
# ============================================================================

DEFAULT_SPC_CONFIGS = {
    "removal_nm": {
        "tolerance_percent": 5.0,  # ±5% from target
        "warning_percent": 3.0,  # ±3% warning
        "window_size": 50,
        "use_target_based_limits": True,
    },
    "wiwnu_percent": {
        "target": 2.5,
        "ucl": 5.0,
        "warning_high": 4.0,
        "lcl": 0.0,
        "window_size": 50,
    },
    "dishing_nm": {
        "target": 20.0,
        "ucl": 100.0,
        "warning_high": 70.0,
        "lcl": 0.0,
        "window_size": 50,
    },
    "erosion_nm": {
        "target": 15.0,
        "ucl": 80.0,
        "warning_high": 60.0,
        "lcl": 0.0,
        "window_size": 50,
    },
    "scratch_count": {
        "target": 0.0,
        "ucl": 5.0,
        "warning_high": 3.0,
        "lcl": 0.0,
        "window_size": 50,
    },
    "particle_count_per_cm2": {
        "target": 0.1,
        "ucl": 1.0,
        "warning_high": 0.5,
        "lcl": 0.0,
        "window_size": 50,
    }
}


# ============================================================================
# Optimization Parameters
# ============================================================================

OPTIMIZATION_CONFIG = {
    "pressure_bounds_psi": (1.5, 5.0),
    "platen_speed_bounds_rpm": (30, 100),
    "head_speed_bounds_rpm": (20, 90),
    "slurry_flow_bounds_sccm": (80, 250),
    "polish_time_bounds_s": (30, 180),

    # Optimization algorithm settings
    "method": "SLSQP",  # scipy.optimize method
    "max_iterations": 100,
    "tolerance": 1e-6,

    # Multi-objective weights
    "removal_weight": 1.0,
    "uniformity_weight": 2.0,  # Higher weight on uniformity
    "throughput_weight": 0.5,

    # Zone optimization
    "zone_pressure_delta_max_psi": 1.5,  # Max difference between zones
}


# ============================================================================
# Preston Model Defaults
# ============================================================================

PRESTON_CONFIG = {
    # Default Preston coefficients by layer type (nm/min per psi*rpm)
    "default_k_values": {
        "ILD": 0.15,
        "STI": 0.13,
        "PMD": 0.16,
        "IMD": 0.15,
        "Cu_bulk": 0.20,
        "Cu_barrier": 0.12,
        "W_bulk": 0.18,
        "W_barrier": 0.11,
        "poly": 0.14,
    },

    # Feature engineering for extended Preston models
    "extended_features": [
        "effective_pressure",
        "relative_velocity",
        "slurry_flow_sccm",
        "pad_age_wafers",
        "slurry_age_days",
    ],

    # Model storage
    "model_dir": "models",
    "model_file_pattern": "preston_{layer}_{tool_id}_{platen_id}.joblib",
}


# ============================================================================
# FDC Configuration
# ============================================================================

FDC_CONFIG = {
    # Signal types to collect
    "signal_types": [
        "friction",
        "motor_current",
        "pad_temperature",
        "slurry_flow",
        "downforce",
        "vibration",
    ],

    # Feature extraction
    "features_to_extract": [
        "mean",
        "std",
        "min",
        "max",
        "range",
        "rms",
        "slope",
        "spectral_energy",
        "peak_frequency",
    ],

    # Storage
    "compression": "gzip",
    "downsampled_points": 200,  # Points to store in JSON for quick viz
    "data_dir": "fdc_data",
}


# ============================================================================
# ML Model Configuration
# ============================================================================

ML_CONFIG = {
    # Anomaly detection
    "anomaly_model": {
        "algorithm": "IsolationForest",
        "contamination": 0.1,
        "n_estimators": 100,
        "max_samples": "auto",
        "model_path": "models/cmp_anomaly_detector.joblib",
    },

    # Response surface modeling
    "response_surface": {
        "algorithms": {
            "linear": {
                "class": "LinearRegression",
            },
            "rf": {
                "class": "RandomForestRegressor",
                "n_estimators": 100,
                "max_depth": 10,
                "min_samples_split": 5,
                "random_state": 42,
            },
            "gbm": {
                "class": "GradientBoostingRegressor",
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 5,
                "random_state": 42,
            },
        },
        "test_size": 0.2,
        "cv_folds": 5,
    },

    # Feature importance threshold
    "feature_importance_threshold": 0.01,
}


# ============================================================================
# DOE Configuration
# ============================================================================

DOE_CONFIG = {
    "designs": {
        "full_factorial": {
            "description": "Full factorial design with all combinations",
        },
        "central_composite": {
            "description": "Central composite design for response surfaces",
            "center_points": 3,
            "alpha": "orthogonal",
        },
        "box_behnken": {
            "description": "Box-Behnken design",
        },
    },

    # Default factor levels
    "default_levels": 3,

    # Blocking
    "enable_blocking": True,
}


# ============================================================================
# Helper Functions
# ============================================================================

def get_layer_targets(layer_type: str) -> Dict[str, float]:
    """
    get process targets for a specific layer type

    Args:
        layer_type: Layer type (e.g., "ILD", "Cu_bulk")

    Returns:
        Dictionary of process targets
    """
    return LAYER_PROCESS_TARGETS.get(layer_type, LAYER_PROCESS_TARGETS["ILD"])


def get_default_spc_config(metric_name: str, layer_type: Optional[str] = None) -> Dict[str, Any]:
    """
    Get default SPC configuration for a metric

    Args:
        metric_name: Metric name (e.g., "removal_nm", "wiwnu_percent")
        layer_type: Optional layer type for target-based limits

    Returns:
        SPC configuration dictionary
    """
    base_config = DEFAULT_SPC_CONFIGS.get(metric_name, DEFAULT_SPC_CONFIGS["wiwnu_percent"])
    config = base_config.copy()

    # For target-based metrics, compute limits from layer targets
    if metric_name == "removal_nm" and layer_type:
        layer_targets = get_layer_targets(layer_type)
        target = layer_targets["target_removal_nm"]
        tol_pct = config.get("tolerance_percent", 5.0)
        warn_pct = config.get("warning_percent", 3.0)

        config["target"] = target
        config["ucl"] = target * (1 + tol_pct / 100)
        config["lcl"] = target * (1 - tol_pct / 100)
        config["warning_high"] = target * (1 + warn_pct / 100)
        config["warning_low"] = target * (1 - warn_pct / 100)

    return config


def calculate_spc_limits_from_target(
    target: float,
    tolerance_percent: float,
    warning_percent: Optional[float] = None
) -> Dict[str, float]:
    """
    Calculate SPC limits from target and tolerances

    Args:
        target: Target value
        tolerance_percent: Tolerance as percentage of target
        warning_percent: Optional warning threshold percentage

    Returns:
        Dictionary with target, ucl, lcl, warning_high, warning_low
    """
    limits = {
        "target": target,
        "ucl": target * (1 + tolerance_percent / 100),
        "lcl": target * (1 - tolerance_percent / 100),
    }

    if warning_percent is not None:
        limits["warning_high"] = target * (1 + warning_percent / 100)
        limits["warning_low"] = target * (1 - warning_percent / 100)

    return limits


def load_cmp_spc_overrides(path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load SPC configuration overrides from JSON file

    Args:
        path: Path to JSON file, defaults to examples/cmp_spc_config.json

    Returns:
        Dictionary of SPC overrides
    """
    if path is None:
        path = str(get_examples_directory() / "cmp_spc_config.json")

    if not os.path.exists(path):
        logger.warning(f"SPC override file not found: {path}")
        return {}

    try:
        with open(path, 'r') as f:
            overrides = json.load(f)
        logger.info(f"Loaded SPC overrides from {path}")
        return overrides
    except Exception as e:
        logger.error(f"Error loading SPC overrides from {path}: {e}")
        return {}


def apply_spc_overrides(
    base_config: Dict[str, Any],
    overrides: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Apply configuration overrides to base config

    Args:
        base_config: Base configuration dictionary
        overrides: Override values

    Returns:
        Merged configuration
    """
    merged = base_config.copy()
    merged.update(overrides)
    return merged


def get_optimization_bounds(parameter_name: str) -> tuple:
    """
    Get optimization bounds for a parameter

    Args:
        parameter_name: Parameter name (e.g., "pressure_psi")

    Returns:
        Tuple of (min, max) bounds
    """
    bounds_key = f"{parameter_name}_bounds"
    if bounds_key in OPTIMIZATION_CONFIG:
        return OPTIMIZATION_CONFIG[bounds_key]
    else:
        logger.warning(f"No bounds defined for {parameter_name}, using default (0, 100)")
        return (0, 100)


def get_preston_k_default(layer_type: str) -> float:
    """
    Get default Preston coefficient for layer type

    Args:
        layer_type: Layer type

    Returns:
        Default Preston k value
    """
    return PRESTON_CONFIG["default_k_values"].get(layer_type, 0.15)

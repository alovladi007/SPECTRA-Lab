"""
PVD Module - Analytics and ML
Derived metrics, SPC, and fault classification
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import func
import joblib
from pathlib import Path
import logging

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from app.modules.pvd.models import PVDRun, PVDRunStep, PVDFilmMeasurement, PVDSPCConfig
from app.modules.pvd.config import (
    get_stress_classification,
    FAULT_CLASSIFIER_CONFIG,
    get_model_directory,
)
from services.shared.spc import SPCEngine, SPCLimits

logger = logging.getLogger(__name__)


# ============================================================================
# Film Metric Computations
# ============================================================================


def compute_run_thickness_summary(run_id: int, session: Session) -> Dict[str, Any]:
    """
    Compute thickness summary statistics for a run.

    Args:
        run_id: PVD run ID
        session: Database session

    Returns:
        Dictionary with thickness statistics and uniformity
    """
    measurements = (
        session.query(PVDFilmMeasurement)
        .filter_by(run_id=run_id)
        .filter(PVDFilmMeasurement.thickness_nm.isnot(None))
        .all()
    )

    if not measurements:
        return {"error": "No thickness measurements found"}

    thicknesses = [m.thickness_nm for m in measurements]

    mean_thick = float(np.mean(thicknesses))
    std_thick = float(np.std(thicknesses, ddof=1)) if len(thicknesses) > 1 else 0.0
    min_thick = float(np.min(thicknesses))
    max_thick = float(np.max(thicknesses))

    # Uniformity: (max - min) / (2 * mean) * 100%
    uniformity = ((max_thick - min_thick) / (2 * mean_thick) * 100) if mean_thick > 0 else 0.0

    return {
        "mean_thickness_nm": mean_thick,
        "std_thickness_nm": std_thick,
        "min_thickness_nm": min_thick,
        "max_thickness_nm": max_thick,
        "uniformity_percent": uniformity,
        "n_measurements": len(measurements),
    }


def compute_run_sheet_res_summary(run_id: int, session: Session) -> Dict[str, Any]:
    """
    Compute sheet resistance summary statistics for a run.

    Args:
        run_id: PVD run ID
        session: Database session

    Returns:
        Dictionary with sheet resistance statistics
    """
    measurements = (
        session.query(PVDFilmMeasurement)
        .filter_by(run_id=run_id)
        .filter(PVDFilmMeasurement.sheet_res_ohm_per_sq.isnot(None))
        .all()
    )

    if not measurements:
        return {"error": "No sheet resistance measurements found"}

    rs_values = [m.sheet_res_ohm_per_sq for m in measurements]

    mean_rs = float(np.mean(rs_values))
    std_rs = float(np.std(rs_values, ddof=1)) if len(rs_values) > 1 else 0.0
    min_rs = float(np.min(rs_values))
    max_rs = float(np.max(rs_values))

    # Uniformity for Rs
    uniformity = ((max_rs - min_rs) / (2 * mean_rs) * 100) if mean_rs > 0 else 0.0

    return {
        "mean_sheet_res": mean_rs,
        "std_sheet_res": std_rs,
        "min_sheet_res": min_rs,
        "max_sheet_res": max_rs,
        "uniformity_percent": uniformity,
        "n_measurements": len(measurements),
    }


def compute_run_stress_summary(run_id: int, session: Session) -> Dict[str, Any]:
    """
    Compute stress summary statistics and classification for a run.

    Args:
        run_id: PVD run ID
        session: Database session

    Returns:
        Dictionary with stress statistics and classification
    """
    measurements = (
        session.query(PVDFilmMeasurement)
        .filter_by(run_id=run_id)
        .filter(PVDFilmMeasurement.stress_mpa.isnot(None))
        .all()
    )

    if not measurements:
        return {"error": "No stress measurements found"}

    stress_values = [m.stress_mpa for m in measurements]

    mean_stress = float(np.mean(stress_values))
    std_stress = float(np.std(stress_values, ddof=1)) if len(stress_values) > 1 else 0.0
    min_stress = float(np.min(stress_values))
    max_stress = float(np.max(stress_values))

    # Classify average stress
    classification = get_stress_classification(mean_stress)

    return {
        "mean_stress_mpa": mean_stress,
        "std_stress_mpa": std_stress,
        "min_stress_mpa": min_stress,
        "max_stress_mpa": max_stress,
        "stress_classification": classification,
        "n_measurements": len(measurements),
    }


def compute_run_adhesion_summary(run_id: int, session: Session) -> Dict[str, Any]:
    """
    Compute adhesion test summary for a run.

    Args:
        run_id: PVD run ID
        session: Database session

    Returns:
        Dictionary with adhesion statistics
    """
    measurements = session.query(PVDFilmMeasurement).filter_by(run_id=run_id).all()

    if not measurements:
        return {"error": "No measurements found"}

    tested = [m for m in measurements if m.adhesion_result.value != "not_tested"]
    passed = [m for m in tested if m.adhesion_result.value == "pass"]
    failed = [m for m in tested if m.adhesion_result.value == "fail"]

    # Calculate average adhesion value for passed tests
    pass_values = [
        m.adhesion_value_n_per_cm for m in passed if m.adhesion_value_n_per_cm is not None
    ]
    mean_adhesion = float(np.mean(pass_values)) if pass_values else None

    failure_rate = (len(failed) / len(tested) * 100) if tested else 0.0

    return {
        "pass_count": len(passed),
        "fail_count": len(failed),
        "failure_rate_percent": failure_rate,
        "mean_adhesion_value": mean_adhesion,
        "n_tested": len(tested),
    }


def compute_run_deposition_rate(run_id: int, session: Session) -> Dict[str, Any]:
    """
    Estimate deposition rate from run data.

    Args:
        run_id: PVD run ID
        session: Database session

    Returns:
        Dictionary with estimated deposition rate
    """
    # Get thickness summary
    thickness_summary = compute_run_thickness_summary(run_id, session)
    if "error" in thickness_summary:
        return thickness_summary

    mean_thickness = thickness_summary["mean_thickness_nm"]

    # Get total deposition time from steps
    steps = session.query(PVDRunStep).filter_by(run_id=run_id).all()

    # Sum time from main deposition steps (exclude preclean, etc.)
    dep_steps = [
        s for s in steps if "sputter" in s.step_name.lower() or "dep" in s.step_name.lower()
    ]
    total_time_s = sum(s.time_s for s in dep_steps if s.time_s is not None)

    if total_time_s == 0:
        return {"error": "No deposition time found in steps"}

    # Convert to minutes and calculate rate
    total_time_min = total_time_s / 60.0
    rate_nm_per_min = mean_thickness / total_time_min if total_time_min > 0 else 0.0

    return {
        "estimated_rate_nm_per_min": rate_nm_per_min,
        "total_dep_time_s": total_time_s,
        "mean_thickness_nm": mean_thickness,
    }


# ============================================================================
# SPC Functions
# ============================================================================


def compute_spc_for_metric(
    metric_name: str, tool_id: int, chamber_id: int, session: Session, window: int = 50
) -> Dict[str, Any]:
    """
    Compute SPC chart data for a specific metric.

    Args:
        metric_name: Metric to monitor (e.g., "thickness_nm", "stress_mpa")
        tool_id: Tool ID
        chamber_id: Chamber ID
        session: Database session
        window: Number of recent runs to analyze

    Returns:
        Dictionary with SPC chart data including limits and violations
    """
    # Get SPC config
    spc_config = (
        session.query(PVDSPCConfig)
        .filter_by(tool_id=tool_id, chamber_id=chamber_id, metric_name=metric_name)
        .first()
    )

    if not spc_config:
        return {"error": f"No SPC config found for {metric_name} on chamber {chamber_id}"}

    # Get recent runs
    runs = (
        session.query(PVDRun)
        .filter_by(tool_id=tool_id, chamber_id=chamber_id)
        .order_by(PVDRun.start_time.desc())
        .limit(window)
        .all()
    )

    if not runs:
        return {"error": "No runs found"}

    # Reverse to chronological order
    runs = list(reversed(runs))

    # Compute metric values for each run
    metric_values = []
    run_ids = []
    timestamps = []

    for run in runs:
        if metric_name == "thickness_nm":
            summary = compute_run_thickness_summary(run.id, session)
            value = summary.get("mean_thickness_nm")
        elif metric_name == "uniformity_percent":
            summary = compute_run_thickness_summary(run.id, session)
            value = summary.get("uniformity_percent")
        elif metric_name == "sheet_res_ohm_per_sq":
            summary = compute_run_sheet_res_summary(run.id, session)
            value = summary.get("mean_sheet_res")
        elif metric_name == "stress_mpa":
            summary = compute_run_stress_summary(run.id, session)
            value = summary.get("mean_stress_mpa")
        elif metric_name == "deposition_rate_nm_per_min":
            summary = compute_run_deposition_rate(run.id, session)
            value = summary.get("estimated_rate_nm_per_min")
        else:
            continue

        if value is not None:
            metric_values.append(value)
            run_ids.append(run.id)
            timestamps.append(run.start_time)

    if not metric_values:
        return {"error": f"No {metric_name} values found for runs"}

    # Create SPC limits object
    limits = SPCLimits(
        center_line=spc_config.target,
        ucl=spc_config.ucl,
        lcl=spc_config.lcl,
        usl=spc_config.usl,
        lsl=spc_config.lsl,
        warning_high=spc_config.warning_limit_high,
        warning_low=spc_config.warning_limit_low,
    )

    # Check Western Electric rules
    violations = SPCEngine.check_western_electric_rules(metric_values, limits)

    # Determine out-of-control indices
    out_of_control_indices = list(set(v.index for v in violations if v.severity == "critical"))

    # Calculate Cpk if spec limits available
    cpk = None
    if spc_config.usl is not None and spc_config.lsl is not None:
        cpk_data = SPCEngine.calculate_cpk(
            metric_values, spc_config.usl, spc_config.lsl, spc_config.target
        )
        cpk = cpk_data["cpk"]

    return {
        "metric_name": metric_name,
        "tool_id": tool_id,
        "chamber_id": chamber_id,
        "run_ids": run_ids,
        "timestamps": timestamps,
        "values": metric_values,
        "center_line": limits.center_line,
        "ucl": limits.ucl,
        "lcl": limits.lcl,
        "warning_high": limits.warning_high,
        "warning_low": limits.warning_low,
        "usl": limits.usl,
        "lsl": limits.lsl,
        "violations": [
            {
                "index": v.index,
                "value": v.value,
                "rule": v.rule,
                "severity": v.severity,
                "description": v.description,
            }
            for v in violations
        ],
        "out_of_control_indices": out_of_control_indices,
        "in_control": len(out_of_control_indices) == 0,
        "cpk": cpk,
    }


# ============================================================================
# ML Fault Classifier
# ============================================================================


def extract_run_features(run_id: int, session: Session) -> Optional[Dict[str, float]]:
    """
    Extract feature vector for a run for ML model.

    Args:
        run_id: PVD run ID
        session: Database session

    Returns:
        Dictionary of features or None if insufficient data
    """
    run = session.query(PVDRun).filter_by(id=run_id).first()
    if not run:
        return None

    # Get steps
    steps = session.query(PVDRunStep).filter_by(run_id=run_id).all()
    if not steps:
        return None

    # Compute average process parameters from main sputter steps
    dep_steps = [
        s for s in steps if "sputter" in s.step_name.lower() or "dep" in s.step_name.lower()
    ]
    if not dep_steps:
        return None

    avg_power = np.mean([s.power_w for s in dep_steps if s.power_w is not None])
    avg_pressure = np.mean([s.pressure_mtorr for s in dep_steps if s.pressure_mtorr is not None])
    avg_argon = np.mean([s.argon_flow_sccm for s in dep_steps if s.argon_flow_sccm is not None])
    avg_reactive = np.mean(
        [s.reactive_gas_flow_sccm for s in dep_steps if s.reactive_gas_flow_sccm is not None]
    )
    avg_bias = np.mean([s.bias_voltage_v for s in dep_steps if s.bias_voltage_v is not None])
    substrate_temp = np.mean(
        [s.substrate_temp_c for s in dep_steps if s.substrate_temp_c is not None]
    )
    total_dep_time = sum([s.time_s for s in dep_steps if s.time_s is not None])

    # Get film metrics
    thickness_summary = compute_run_thickness_summary(run_id, session)
    rate_summary = compute_run_deposition_rate(run_id, session)
    stress_summary = compute_run_stress_summary(run_id, session)

    # Get recipe nominal thickness
    nominal_thickness = (
        run.recipe.nominal_thickness_nm if run.recipe and run.recipe.nominal_thickness_nm else 100.0
    )

    # Calculate thickness error
    mean_thickness = thickness_summary.get("mean_thickness_nm", nominal_thickness)
    thickness_error_pct = (
        abs((mean_thickness - nominal_thickness) / nominal_thickness * 100)
        if nominal_thickness > 0
        else 0
    )

    # Get measurements for defect density
    measurements = session.query(PVDFilmMeasurement).filter_by(run_id=run_id).all()
    defect_densities = [
        m.defect_density_per_cm2 for m in measurements if m.defect_density_per_cm2 is not None
    ]
    avg_defects = np.mean(defect_densities) if defect_densities else 0.0

    features = {
        "avg_power_w": avg_power,
        "avg_pressure_mtorr": avg_pressure,
        "avg_argon_flow_sccm": avg_argon,
        "avg_reactive_flow_sccm": avg_reactive,
        "avg_bias_v": avg_bias,
        "substrate_temp_c": substrate_temp,
        "total_dep_time_s": total_dep_time,
        "deposition_rate_nm_per_min": rate_summary.get("estimated_rate_nm_per_min", 0.0),
        "thickness_error_percent": thickness_error_pct,
        "uniformity_percent": thickness_summary.get("uniformity_percent", 0.0),
        "abs_stress_mpa": abs(stress_summary.get("mean_stress_mpa", 0.0)),
        "defect_density_per_cm2": avg_defects,
    }

    return features


def train_simple_fault_classifier(session: Session) -> Dict[str, Any]:
    """
    Train a simple Random Forest classifier to predict faults.

    Args:
        session: Database session

    Returns:
        Dictionary with training results and model path
    """
    logger.info("Starting fault classifier training...")

    # Get all completed runs with measurements
    runs = session.query(PVDRun).filter_by(status="completed").all()

    if len(runs) < 10:
        return {"error": "Insufficient data for training (need at least 10 runs)"}

    # Extract features and labels
    feature_list = []
    labels = []

    for run in runs:
        features = extract_run_features(run.id, session)
        if features is None:
            continue

        # Label as fault if:
        # 1. High defect density (> 5 defects/cm²)
        # 2. Poor uniformity (> 5%)
        # 3. High stress (> 250 MPa absolute)
        is_fault = (
            features["defect_density_per_cm2"] > 5.0
            or features["uniformity_percent"] > 5.0
            or features["abs_stress_mpa"] > 250.0
            or features["thickness_error_percent"] > 5.0
        )

        feature_list.append(features)
        labels.append(1 if is_fault else 0)

    if len(feature_list) < 10:
        return {"error": "Insufficient valid training samples"}

    # Convert to DataFrame
    df = pd.DataFrame(feature_list)
    X = df[FAULT_CLASSIFIER_CONFIG["feature_list"]].values
    y = np.array(labels)

    logger.info(f"Training with {len(X)} samples, {sum(y)} faults ({sum(y)/len(y)*100:.1f}%)")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=FAULT_CLASSIFIER_CONFIG["test_split"],
        random_state=FAULT_CLASSIFIER_CONFIG["random_forest_params"]["random_state"],
        stratify=y if sum(y) > 0 and sum(y) < len(y) else None,
    )

    # Train Random Forest
    clf = RandomForestClassifier(**FAULT_CLASSIFIER_CONFIG["random_forest_params"])
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # Feature importance
    feature_importance = dict(
        zip(FAULT_CLASSIFIER_CONFIG["feature_list"], clf.feature_importances_.tolist())
    )

    # Save model
    model_dir = get_model_directory()
    model_path = model_dir / "pvd_fault_classifier.joblib"
    joblib.dump(clf, model_path)

    logger.info(f"Model saved to {model_path}")
    logger.info(
        f"Accuracy: {accuracy:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}"
    )

    return {
        "success": True,
        "model_path": str(model_path),
        "metrics": {"accuracy": accuracy, "precision": precision, "recall": recall, "f1_score": f1},
        "training_size": len(X_train),
        "test_size": len(X_test),
        "fault_percentage": float(sum(y) / len(y) * 100),
        "feature_importance": feature_importance,
    }


def predict_fault_likelihood_for_run(run_id: int, session: Session) -> Dict[str, Any]:
    """
    Predict fault likelihood for a specific run.

    Args:
        run_id: PVD run ID
        session: Database session

    Returns:
        Dictionary with prediction and probability
    """
    # Extract features
    features = extract_run_features(run_id, session)
    if features is None:
        return {"error": "Could not extract features for run"}

    # Load model
    model_path = get_model_directory() / "pvd_fault_classifier.joblib"
    if not model_path.exists():
        return {"error": "Model not trained yet. Please train the classifier first."}

    try:
        clf = joblib.load(model_path)
    except Exception as e:
        return {"error": f"Could not load model: {e}"}

    # Prepare feature vector
    feature_vector = np.array(
        [features[f] for f in FAULT_CLASSIFIER_CONFIG["feature_list"]]
    ).reshape(1, -1)

    # Predict
    probability = clf.predict_proba(feature_vector)[0][1]  # Probability of fault (class 1)
    prediction = (
        "fault"
        if probability > FAULT_CLASSIFIER_CONFIG["fault_probability_threshold"]
        else "in_control"
    )

    return {"probability": float(probability), "prediction": prediction, "features": features}

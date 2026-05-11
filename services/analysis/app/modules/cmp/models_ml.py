"""
CMP Module - Machine Learning Models
Anomaly detection and predictive analytics
"""

from typing import Dict, Any
from sqlalchemy.orm import Session
from sklearn.ensemble import IsolationForest
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
import logging

from app.modules.cmp.models import CMPRun
from app.modules.cmp.fdc_timeseries import extract_fdc_features_for_run
from app.modules.cmp.config import get_models_directory, ML_CONFIG

logger = logging.getLogger(__name__)


def train_cmp_anomaly_detector(
    session: Session, min_samples: int = 30, contamination: float = 0.1
) -> Dict[str, Any]:
    """
    Train anomaly detector using IsolationForest

    Args:
        session: Database session
        min_samples: Minimum samples required
        contamination: Expected fraction of anomalies

    Returns:
        Training results
    """
    # Get all runs with metrics
    runs = session.query(CMPRun).filter(CMPRun.mean_removal_nm.isnot(None)).all()

    if len(runs) < min_samples:
        raise ValueError(f"Insufficient data: need at least {min_samples} runs, found {len(runs)}")

    # Extract features
    feature_list = []
    feature_names = [
        "mean_removal_nm",
        "std_removal_nm",
        "mean_wiwnu_percent",
        "mean_dishing_nm",
        "mean_erosion_nm",
        "total_defect_count",
    ]

    X = []
    run_ids = []

    for run in runs:
        features = []
        valid = True

        for fname in feature_names:
            val = getattr(run, fname, None)
            if val is None:
                valid = False
                break
            features.append(float(val))

        # Add FDC features if available
        fdc_features = extract_fdc_features_for_run(run.id, session)
        if "friction_mean" in fdc_features:
            features.extend(
                [
                    fdc_features.get("friction_mean", 0.0),
                    fdc_features.get("friction_std", 0.0),
                    fdc_features.get("motor_current_mean", 0.0),
                    fdc_features.get("motor_current_std", 0.0),
                ]
            )
            if not feature_list:  # First time
                feature_names.extend(
                    ["friction_mean", "friction_std", "motor_current_mean", "motor_current_std"]
                )

        if valid and len(features) > 0:
            X.append(features)
            run_ids.append(run.id)

    if len(X) < min_samples:
        raise ValueError(f"Insufficient valid data: {len(X)}")

    X = np.array(X)

    # Train IsolationForest
    model = IsolationForest(
        n_estimators=ML_CONFIG["anomaly_model"]["n_estimators"],
        contamination=contamination,
        random_state=42,
    )
    model.fit(X)

    # Save model
    models_dir = get_models_directory()
    model_path = models_dir / "cmp_anomaly_detector.joblib"
    joblib.dump({"model": model, "feature_names": feature_names}, model_path)

    return {
        "model_path": str(model_path),
        "n_samples": len(X),
        "n_features": X.shape[1],
        "contamination": contamination,
        "train_date": datetime.utcnow(),
        "feature_list": feature_names,
    }


def score_run_anomaly(run_id: int, session: Session) -> Dict[str, Any]:
    """
    Score anomaly for a run

    Args:
        run_id: CMPRun ID
        session: Database session

    Returns:
        Anomaly score and probability
    """
    run = session.query(CMPRun).filter_by(id=run_id).first()
    if not run:
        raise ValueError(f"Run {run_id} not found")

    # Load model
    models_dir = get_models_directory()
    model_path = models_dir / "cmp_anomaly_detector.joblib"

    if not model_path.exists():
        raise FileNotFoundError("Anomaly detector model not found. Train model first.")

    model_data = joblib.load(model_path)
    model = model_data["model"]
    feature_names = model_data["feature_names"]

    # Extract features
    features = []
    for fname in feature_names:
        if fname.startswith("friction_") or fname.startswith("motor_current_"):
            fdc_features = extract_fdc_features_for_run(run_id, session)
            val = fdc_features.get(fname, 0.0)
        else:
            val = getattr(run, fname, None)
            if val is None:
                val = 0.0

        features.append(float(val))

    X = np.array([features])

    # Score
    anomaly_score = model.score_samples(X)[0]
    prediction = model.predict(X)[0]
    is_anomaly = prediction == -1

    # Convert score to probability (0-1, higher = more anomalous)
    anomaly_probability = 1 / (1 + np.exp(anomaly_score))  # Sigmoid transform

    return {
        "run_id": run_id,
        "anomaly_score": float(anomaly_score),
        "anomaly_probability": float(anomaly_probability),
        "is_anomaly": bool(is_anomaly),
        "features_used": feature_names,
        "model_path": str(model_path),
    }

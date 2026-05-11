"""
CMP Module - Design of Experiments
DOE planning, execution tracking, and response surface modeling
"""

from typing import Dict, Any, List
from sqlalchemy.orm import Session
from itertools import product
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import logging

from app.modules.cmp.models import CMPDoePlan, CMPDoeRun, CMPResponseSurfaceModel, LayerType
from app.modules.cmp.config import get_models_directory

logger = logging.getLogger(__name__)


def generate_doe_plan(
    name: str,
    layer_type: str,
    factors: Dict[str, List[float]],
    design_type: str = "full_factorial",
    session: Session = None,
) -> Dict[str, Any]:
    """
    Generate DOE plan

    Args:
        name: Plan name
        layer_type: Layer type
        factors: Factor names and levels
        design_type: Design type
        session: Database session

    Returns:
        DOE plan details
    """
    # Create DOE plan
    doe_plan = CMPDoePlan(
        name=name, layer_type=LayerType(layer_type), design_type=design_type, factors_json=factors
    )

    if session:
        session.add(doe_plan)
        session.flush()

    # Generate factor combinations
    if design_type == "full_factorial":
        factor_names = list(factors.keys())
        factor_levels = [factors[name] for name in factor_names]
        combinations = list(product(*factor_levels))

        doe_runs = []
        for combo in combinations:
            settings = {name: value for name, value in zip(factor_names, combo)}

            doe_run = CMPDoeRun(
                doe_plan_id=doe_plan.id if session else None,
                factor_settings_json=settings,
                pressure_psi=settings.get("pressure_psi"),
                platen_speed_rpm=settings.get("platen_speed_rpm"),
                head_speed_rpm=settings.get("head_speed_rpm"),
                slurry_flow_sccm=settings.get("slurry_flow_sccm"),
                polish_time_s=settings.get("polish_time_s"),
            )

            if session:
                session.add(doe_run)

            doe_runs.append(settings)

        if session:
            session.commit()

        return {
            "doe_plan_id": doe_plan.id if session else None,
            "name": name,
            "layer_type": layer_type,
            "design_type": design_type,
            "n_runs_planned": len(combinations),
            "factor_combinations": doe_runs,
        }

    else:
        raise ValueError(f"Design type '{design_type}' not yet implemented")


def attach_run_to_doe(
    doe_run_id: int, run_id: int, session: Session, responses: Dict[str, float]
) -> None:
    """
    Attach completed run to DOE point

    Args:
        doe_run_id: CMPDoeRun ID
        run_id: CMPRun ID
        session: Database session
        responses: Response metrics
    """
    doe_run = session.query(CMPDoeRun).filter_by(id=doe_run_id).first()
    if not doe_run:
        raise ValueError(f"DOE run {doe_run_id} not found")

    doe_run.run_id = run_id
    doe_run.removal_nm = responses.get("removal_nm")
    doe_run.wiwnu_percent = responses.get("wiwnu_percent")
    doe_run.dishing_nm = responses.get("dishing_nm")
    doe_run.erosion_nm = responses.get("erosion_nm")
    doe_run.defects_count = responses.get("defects_count")

    session.commit()


def fit_response_surface_model(
    doe_plan_id: int,
    target_metric: str,
    session: Session,
    model_type: str = "rf",
    test_size: float = 0.2,
) -> Dict[str, Any]:
    """
    Fit response surface model from DOE results

    Args:
        doe_plan_id: DOE plan ID
        target_metric: Target metric name
        session: Database session
        model_type: Model type ("linear", "rf", "gbm")
        test_size: Test set fraction

    Returns:
        Training results
    """
    # Get DOE runs
    doe_runs = session.query(CMPDoeRun).filter_by(doe_plan_id=doe_plan_id).all()

    # Filter runs with responses
    completed_runs = [r for r in doe_runs if getattr(r, target_metric, None) is not None]

    if len(completed_runs) < 10:
        raise ValueError(
            f"Insufficient data: need at least 10 completed runs, found {len(completed_runs)}"
        )

    # Build feature matrix
    X = []
    y = []
    feature_names = []

    first_run = completed_runs[0]
    settings = first_run.factor_settings_json
    feature_names = list(settings.keys())

    for doe_run in completed_runs:
        settings = doe_run.factor_settings_json
        X.append([settings[name] for name in feature_names])
        y.append(getattr(doe_run, target_metric))

    X = np.array(X)
    y = np.array(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Train model
    if model_type == "linear":
        model = LinearRegression()
    elif model_type == "rf":
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    elif model_type == "gbm":
        model = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.fit(X_train, y_train)

    # Evaluate
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)
    mae_train = mean_absolute_error(y_train, y_train_pred)
    mae_test = mean_absolute_error(y_test, y_test_pred)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

    # Save model
    models_dir = get_models_directory()
    model_filename = f"rsm_{doe_plan_id}_{target_metric}_{model_type}.joblib"
    model_path = models_dir / model_filename
    joblib.dump(model, model_path)

    # Save to database
    rsm_model = CMPResponseSurfaceModel(
        doe_plan_id=doe_plan_id,
        model_type=model_type,
        target_metric=target_metric,
        model_path=str(model_path),
        features_json=feature_names,
        r2_train=r2_train,
        r2_val=r2_test,
        mae_train=mae_train,
        mae_val=mae_test,
        rmse_train=rmse_train,
        rmse_val=rmse_test,
        train_date=datetime.utcnow(),
        n_samples_train=len(X_train),
        n_samples_val=len(X_test),
    )
    session.add(rsm_model)
    session.commit()

    return {
        "model_id": rsm_model.id,
        "model_type": model_type,
        "target_metric": target_metric,
        "model_path": str(model_path),
        "features": feature_names,
        "r2_train": r2_train,
        "r2_val": r2_test,
        "mae_train": mae_train,
        "mae_val": mae_test,
        "rmse_train": rmse_train,
        "rmse_val": rmse_test,
        "n_samples_train": len(X_train),
        "n_samples_val": len(X_test),
    }

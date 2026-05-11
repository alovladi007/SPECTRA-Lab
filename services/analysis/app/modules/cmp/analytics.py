"""
CMP Module - Analytics Functions
Metrics computation, Preston modeling, and SPC analysis
"""

from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import and_
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from datetime import datetime
import logging

from app.modules.cmp.models import (
    CMPRun,
    CMPRunWafer,
    CMPRunSiteMeasurement,
    CMPPrestonModel,
    CMPSPCConfig,
)
from app.modules.cmp.config import get_layer_targets, get_default_spc_config
from services.shared.spc import SPCEngine, SPCLimits

logger = logging.getLogger(__name__)


# ============================================================================
# Wafer-Level Metrics
# ============================================================================


def compute_wafer_level_metrics(run_wafer_id: int, session: Session) -> Optional[Dict[str, Any]]:
    """
    Compute wafer-level metrics from site measurements

    Args:
        run_wafer_id: CMPRunWafer ID
        session: Database session

    Returns:
        Dictionary with wafer metrics
    """
    wafer = session.query(CMPRunWafer).filter_by(id=run_wafer_id).first()
    if not wafer:
        return None

    sites = session.query(CMPRunSiteMeasurement).filter_by(run_wafer_id=run_wafer_id).all()
    if not sites:
        return None

    # Calculate removal statistics
    removals = [s.removal_nm for s in sites if s.removal_nm is not None]
    if not removals:
        # Calculate from pre/post
        for site in sites:
            if site.pre_thickness_nm and site.post_thickness_nm:
                site.removal_nm = site.pre_thickness_nm - site.post_thickness_nm
                removals.append(site.removal_nm)

    if not removals:
        return None

    mean_removal = np.mean(removals)
    std_removal = np.std(removals)
    min_removal = np.min(removals)
    max_removal = np.max(removals)

    # WIWNU (Within-Wafer Non-Uniformity)
    wiwnu = ((max_removal - min_removal) / (2 * mean_removal) * 100) if mean_removal > 0 else 0.0

    # Dishing and erosion
    dishing_values = [s.local_dishing_nm for s in sites if s.local_dishing_nm is not None]
    erosion_values = [s.local_erosion_nm for s in sites if s.local_erosion_nm is not None]

    metrics = {
        "run_wafer_id": run_wafer_id,
        "removal_nm": mean_removal,
        "std_removal_nm": std_removal,
        "min_removal_nm": min_removal,
        "max_removal_nm": max_removal,
        "wiwnu_percent": wiwnu,
        "dishing_nm": np.mean(dishing_values) if dishing_values else None,
        "erosion_nm": np.mean(erosion_values) if erosion_values else None,
        "site_count": len(sites),
    }

    # Update wafer record
    wafer.removal_nm = mean_removal
    wafer.wiwnu_percent = wiwnu
    wafer.dishing_nm = metrics.get("dishing_nm")
    wafer.erosion_nm = metrics.get("erosion_nm")
    session.commit()

    return metrics


# ============================================================================
# Run-Level Metrics
# ============================================================================


def compute_run_level_metrics(run_id: int, session: Session) -> Optional[Dict[str, Any]]:
    """
    Compute run-level aggregated metrics

    Args:
        run_id: CMPRun ID
        session: Database session

    Returns:
        Dictionary with run metrics
    """
    run = session.query(CMPRun).filter_by(id=run_id).first()
    if not run:
        return None

    wafers = session.query(CMPRunWafer).filter_by(run_id=run_id).all()
    if not wafers:
        return None

    # Compute metrics for each wafer first
    for wafer in wafers:
        compute_wafer_level_metrics(wafer.id, session)

    # Refresh wafers
    session.refresh(run)
    wafers = session.query(CMPRunWafer).filter_by(run_id=run_id).all()

    # Aggregate across wafers
    removals = [w.removal_nm for w in wafers if w.removal_nm is not None]
    wiwnudefinition = [w.wiwnu_percent for w in wafers if w.wiwnu_percent is not None]
    dishing = [w.dishing_nm for w in wafers if w.dishing_nm is not None]
    erosion = [w.erosion_nm for w in wafers if w.erosion_nm is not None]
    scratches = [w.scratch_count for w in wafers if w.scratch_count is not None]

    metrics = {
        "run_id": run_id,
        "wafer_count": len(wafers),
        "mean_removal_nm": np.mean(removals) if removals else None,
        "std_removal_nm": np.std(removals) if removals else None,
        "min_removal_nm": np.min(removals) if removals else None,
        "max_removal_nm": np.max(removals) if removals else None,
        "mean_wiwnu_percent": np.mean(wiwnu) if wiwnu else None,
        "mean_dishing_nm": np.mean(dishing) if dishing else None,
        "mean_erosion_nm": np.mean(erosion) if erosion else None,
        "total_defect_count": sum(scratches) if scratches else 0,
    }

    # Update run record
    run.mean_removal_nm = metrics["mean_removal_nm"]
    run.std_removal_nm = metrics["std_removal_nm"]
    run.mean_wiwnu_percent = metrics["mean_wiwnu_percent"]
    run.mean_dishing_nm = metrics["mean_dishing_nm"]
    run.mean_erosion_nm = metrics["mean_erosion_nm"]
    run.total_defect_count = metrics["total_defect_count"]
    session.commit()

    return metrics


def compute_layer_summary(layer_type: str, session: Session, last_n: int = 100) -> Dict[str, Any]:
    """
    Compute summary statistics for a layer type

    Args:
        layer_type: Layer type (e.g., "ILD", "Cu_bulk")
        session: Database session
        last_n: Number of recent runs to include

    Returns:
        Summary statistics dictionary
    """
    from app.modules.cmp.models import CMPRecipe, LayerType

    runs = (
        session.query(CMPRun)
        .join(CMPRecipe)
        .filter(CMPRecipe.layer_type == LayerType(layer_type))
        .order_by(CMPRun.start_time.desc())
        .limit(last_n)
        .all()
    )

    if not runs:
        return {"layer_type": layer_type, "run_count": 0}

    # Compute metrics for all runs
    for run in runs:
        if run.mean_removal_nm is None:
            compute_run_level_metrics(run.id, session)

    # Refresh
    runs = (
        session.query(CMPRun)
        .join(CMPRecipe)
        .filter(CMPRecipe.layer_type == LayerType(layer_type))
        .order_by(CMPRun.start_time.desc())
        .limit(last_n)
        .all()
    )

    removals = [r.mean_removal_nm for r in runs if r.mean_removal_nm]
    wiwnuy = [r.mean_wiwnu_percent for r in runs if r.mean_wiwnu_percent]
    dishing = [r.mean_dishing_nm for r in runs if r.mean_dishing_nm]
    erosion = [r.mean_erosion_nm for r in runs if r.mean_erosion_nm]

    return {
        "layer_type": layer_type,
        "run_count": len(runs),
        "mean_removal_nm": np.mean(removals) if removals else None,
        "std_removal_nm": np.std(removals) if removals else None,
        "mean_wiwnu_percent": np.mean(wiwnu) if wiwnu else None,
        "mean_dishing_nm": np.mean(dishing) if dishing else None,
        "mean_erosion_nm": np.mean(erosion) if erosion else None,
    }


# ============================================================================
# Preston Modeling
# ============================================================================


def fit_preston_model_for_layer(
    tool_id: int, platen_id: int, layer_type: str, session: Session, pad_id: Optional[int] = None
) -> Dict[str, Any]:
    """
    Fit Preston equation model: MRR = k * P * V + intercept

    Args:
        tool_id: Tool ID
        platen_id: Platen ID
        layer_type: Layer type
        session: Database session
        pad_id: Optional pad ID

    Returns:
        Model fit results
    """
    from app.modules.cmp.models import CMPRecipe, CMPRecipeZoneParam, LayerType

    # Get runs for this tool/platen/layer
    runs = (
        session.query(CMPRun)
        .join(CMPRecipe)
        .filter(
            and_(
                CMPRun.tool_id == tool_id,
                CMPRun.platen_id == platen_id,
                CMPRecipe.layer_type == LayerType(layer_type),
                CMPRun.mean_removal_nm.isnot(None),
            )
        )
        .all()
    )

    if len(runs) < 5:
        raise ValueError(f"Insufficient data: need at least 5 runs, found {len(runs)}")

    # Build feature matrix
    X = []
    y = []

    for run in runs:
        if not run.recipe:
            continue

        # Get zone parameters
        zone_params = session.query(CMPRecipeZoneParam).filter_by(recipe_id=run.recipe_id).all()
        if not zone_params:
            continue

        # Calculate effective pressure and velocity
        avg_pressure = np.mean([zp.pressure_psi for zp in zone_params])
        avg_platen_speed = np.mean(
            [zp.platen_speed_rpm for zp in zone_params if zp.platen_speed_rpm]
        )

        if avg_platen_speed == 0:
            continue

        # Calculate MRR (nm/min)
        mrr = (run.mean_removal_nm / run.recipe.total_polish_time_s) * 60

        # Feature: P * V (pressure * velocity)
        pv = avg_pressure * avg_platen_speed

        X.append([pv])
        y.append(mrr)

    if len(X) < 5:
        raise ValueError(f"Insufficient valid data points: {len(X)}")

    X = np.array(X)
    y = np.array(y)

    # Fit linear regression
    model = LinearRegression()
    model.fit(X, y)

    k_coeff = model.coef_[0]
    intercept = model.intercept_

    # Calculate metrics
    y_pred = model.predict(X)
    rmse = np.sqrt(np.mean((y - y_pred) ** 2))
    r2 = model.score(X, y)
    mae = np.mean(np.abs(y - y_pred))

    # Save model to database
    preston_model = CMPPrestonModel(
        tool_id=tool_id,
        platen_id=platen_id,
        layer_type=LayerType(layer_type),
        pad_id=pad_id,
        k_coeff=k_coeff,
        intercept=intercept,
        rmse=rmse,
        r2=r2,
        mae=mae,
        fit_date=datetime.utcnow(),
        n_samples=len(X),
        features_used=["pressure_x_velocity"],
    )
    session.add(preston_model)
    session.commit()

    return {
        "model_id": preston_model.id,
        "k_coeff": k_coeff,
        "intercept": intercept,
        "rmse": rmse,
        "r2": r2,
        "mae": mae,
        "n_samples": len(X),
    }


def predict_mrr_from_recipe(recipe_id: int, session: Session) -> Dict[str, Any]:
    """
    Predict MRR using Preston model

    Args:
        recipe_id: Recipe ID
        session: Database session

    Returns:
        Prediction results
    """
    from app.modules.cmp.models import CMPRecipe, CMPRecipeZoneParam

    recipe = session.query(CMPRecipe).filter_by(id=recipe_id).first()
    if not recipe:
        raise ValueError(f"Recipe {recipe_id} not found")

    # Get Preston model
    model = (
        session.query(CMPPrestonModel)
        .filter_by(
            tool_id=recipe.tool_id,
            platen_id=recipe.platen_id,
            layer_type=recipe.layer_type,
            is_active=True,
        )
        .order_by(CMPPrestonModel.fit_date.desc())
        .first()
    )

    if not model:
        from app.modules.cmp.config import get_preston_k_default

        k = get_preston_k_default(recipe.layer_type.value)
        intercept = 0.0
        model_used = f"Default k={k}"
    else:
        k = model.k_coeff
        intercept = model.intercept
        model_used = f"Fitted model ID {model.id}"

    # Get zone parameters
    zone_params = session.query(CMPRecipeZoneParam).filter_by(recipe_id=recipe_id).all()
    avg_pressure = np.mean([zp.pressure_psi for zp in zone_params])
    avg_platen_speed = np.mean([zp.platen_speed_rpm for zp in zone_params if zp.platen_speed_rpm])

    pv = avg_pressure * avg_platen_speed
    predicted_mrr = k * pv + intercept

    return {
        "recipe_id": recipe_id,
        "recipe_name": recipe.name,
        "layer_type": recipe.layer_type.value,
        "predicted_mrr_nm_per_min": predicted_mrr,
        "model_used": model_used,
    }


# ============================================================================
# SPC Analysis
# ============================================================================


def compute_spc_for_metric(
    metric_name: str,
    tool_id: int,
    platen_id: int,
    layer_type: str,
    session: Session,
    window: int = 50,
    spc_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute SPC chart for a metric

    Args:
        metric_name: Metric name (e.g., "removal_nm", "wiwnu_percent")
        tool_id: Tool ID
        platen_id: Platen ID
        layer_type: Layer type
        session: Database session
        window: Number of recent runs
        spc_config: Optional SPC configuration

    Returns:
        SPC chart data
    """
    from app.modules.cmp.models import CMPRecipe, LayerType

    # Get recent runs
    runs = (
        session.query(CMPRun)
        .join(CMPRecipe)
        .filter(
            and_(
                CMPRun.tool_id == tool_id,
                CMPRun.platen_id == platen_id,
                CMPRecipe.layer_type == LayerType(layer_type),
            )
        )
        .order_by(CMPRun.start_time.desc())
        .limit(window)
        .all()
    )

    runs = list(reversed(runs))  # Chronological order

    if not runs:
        return {
            "metric_name": metric_name,
            "tool_id": tool_id,
            "platen_id": platen_id,
            "layer_type": layer_type,
            "values": [],
            "violations": [],
        }

    # Extract metric values
    values = []
    run_ids = []
    timestamps = []

    for run in runs:
        val = (
            getattr(run, f"mean_{metric_name}", None)
            if "mean_" not in metric_name
            else getattr(run, metric_name, None)
        )
        if val is not None:
            values.append(float(val))
            run_ids.append(run.id)
            timestamps.append(run.start_time)

    if not values:
        return {"metric_name": metric_name, "values": [], "violations": []}

    # Get SPC config
    if not spc_config:
        config = get_default_spc_config(metric_name, layer_type)
    else:
        config = spc_config

    # Create limits
    limits = SPCLimits(
        target=config.get("target"),
        ucl=config.get("ucl"),
        lcl=config.get("lcl"),
        warning_high=config.get("warning_high"),
        warning_low=config.get("warning_low"),
    )

    # Check for violations
    violations = SPCEngine.check_western_electric_rules(values, limits)

    # Calculate Cpk if we have spec limits
    cpk = None
    if limits.ucl and limits.lcl:
        cpk_result = SPCEngine.calculate_cpk(values, limits.ucl, limits.lcl, limits.target)
        cpk = cpk_result.get("cpk")

    return {
        "metric_name": metric_name,
        "tool_id": tool_id,
        "platen_id": platen_id,
        "layer_type": layer_type,
        "run_ids": run_ids,
        "timestamps": timestamps,
        "values": values,
        "target": limits.target,
        "ucl": limits.ucl,
        "lcl": limits.lcl,
        "warning_high": limits.warning_high,
        "warning_low": limits.warning_low,
        "violations": [
            {"index": v.index, "rule_name": v.rule_name, "severity": v.severity} for v in violations
        ],
        "cpk": cpk,
        "window_size": len(values),
    }

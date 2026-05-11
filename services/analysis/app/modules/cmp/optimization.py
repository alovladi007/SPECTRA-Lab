"""
CMP Module - Process Optimization
Recipe and zone pressure optimization
"""

from typing import Dict, Any, List, Tuple
from sqlalchemy.orm import Session
from scipy.optimize import minimize, differential_evolution
import numpy as np
import logging

from app.modules.cmp.models import CMPRecipe, CMPRecipeZoneParam, CMPPrestonModel, LayerType
from app.modules.cmp.config import get_layer_targets, get_optimization_bounds, OPTIMIZATION_CONFIG

logger = logging.getLogger(__name__)


def suggest_recipe_for_target(
    layer_type: str,
    target_removal_nm: float,
    constraints: Dict[str, float],
    session: Session,
    tool_id: int = None,
    platen_id: int = None,
) -> Dict[str, Any]:
    """
    Suggest recipe parameters to achieve target removal

    Args:
        layer_type: Layer type
        target_removal_nm: Target removal in nm
        constraints: Constraints dict
        session: Database session
        tool_id: Optional tool ID
        platen_id: Optional platen ID

    Returns:
        Suggested recipe parameters
    """
    # Get Preston model
    if tool_id and platen_id:
        model = (
            session.query(CMPPrestonModel)
            .filter_by(
                tool_id=tool_id,
                platen_id=platen_id,
                layer_type=LayerType(layer_type),
                is_active=True,
            )
            .first()
        )
    else:
        model = None

    if model:
        k = model.k_coeff
        intercept = model.intercept
    else:
        from app.modules.cmp.config import get_preston_k_default

        k = get_preston_k_default(layer_type)
        intercept = 0.0

    # Get typical polish time
    layer_targets = get_layer_targets(layer_type)
    typical_time_s = constraints.get("max_polish_time_s", 90.0)

    # Calculate required MRR
    target_mrr = (target_removal_nm / typical_time_s) * 60  # nm/min

    # Optimization objective
    def objective(x):
        pressure, platen_speed, head_speed, slurry_flow, time_s = x

        # Predict MRR using Preston
        pv = pressure * platen_speed
        predicted_mrr = k * pv + intercept

        # Predict removal
        predicted_removal = (predicted_mrr * time_s) / 60

        # Predict WIWNU (simple heuristic)
        # Higher speed differential and more uniform pressure = lower WIWNU
        predicted_wiwnu = 3.0 - (head_speed / platen_speed) * 0.5

        # Predict dishing (increases with higher pressure)
        predicted_dishing = 20.0 + (pressure - 3.0) * 15.0

        # Multi-objective: minimize deviation from target
        removal_error = abs(predicted_removal - target_removal_nm)
        wiwnu_penalty = max(0, predicted_wiwnu - constraints.get("max_wiwnu_percent", 5.0)) * 100
        dishing_penalty = max(0, predicted_dishing - constraints.get("max_dishing_nm", 100.0))
        time_penalty = max(0, time_s - constraints.get("max_polish_time_s", 150.0))

        cost = (
            removal_error
            + wiwnu_penalty * OPTIMIZATION_CONFIG["uniformity_weight"]
            + dishing_penalty * 0.5
            + time_penalty * OPTIMIZATION_CONFIG["throughput_weight"]
        )

        return cost

    # Bounds
    bounds = [
        get_optimization_bounds("pressure_psi"),
        get_optimization_bounds("platen_speed_rpm"),
        get_optimization_bounds("head_speed_rpm"),
        get_optimization_bounds("slurry_flow_sccm"),
        get_optimization_bounds("polish_time_s"),
    ]

    # Initial guess (typical values)
    x0 = [
        layer_targets["typical_pressure_psi"],
        layer_targets["typical_platen_speed_rpm"],
        layer_targets["typical_platen_speed_rpm"] - 5,
        layer_targets["typical_slurry_flow_sccm"],
        typical_time_s,
    ]

    # Optimize
    result = minimize(
        objective,
        x0,
        bounds=bounds,
        method=OPTIMIZATION_CONFIG["method"],
        options={"maxiter": OPTIMIZATION_CONFIG["max_iterations"]},
    )

    (
        suggested_pressure,
        suggested_platen_speed,
        suggested_head_speed,
        suggested_slurry_flow,
        suggested_time,
    ) = result.x

    # Predict outcomes
    pv = suggested_pressure * suggested_platen_speed
    predicted_mrr = k * pv + intercept
    predicted_removal = (predicted_mrr * suggested_time) / 60
    predicted_wiwnu = 3.0 - (suggested_head_speed / suggested_platen_speed) * 0.5
    predicted_dishing = 20.0 + (suggested_pressure - 3.0) * 15.0

    return {
        "layer_type": layer_type,
        "target_removal_nm": target_removal_nm,
        "constraints_applied": constraints,
        "suggested_pressure_psi": float(suggested_pressure),
        "suggested_platen_speed_rpm": float(suggested_platen_speed),
        "suggested_head_speed_rpm": float(suggested_head_speed),
        "suggested_slurry_flow_sccm": float(suggested_slurry_flow),
        "suggested_time_s": float(suggested_time),
        "predicted_removal_nm": float(predicted_removal),
        "predicted_wiwnu_percent": float(predicted_wiwnu),
        "predicted_dishing_nm": float(predicted_dishing),
        "predicted_mrr_nm_per_min": float(predicted_mrr),
        "optimization_method": OPTIMIZATION_CONFIG["method"],
        "iterations": result.nit,
        "success": bool(result.success),
        "message": result.message if hasattr(result, "message") else "Optimization complete",
    }


def optimize_zone_pressures_for_uniformity(
    recipe_id: int, session: Session, max_iterations: int = 50, target_wiwnu_percent: float = 2.0
) -> Dict[str, Any]:
    """
    Optimize zone pressures to improve uniformity

    Args:
        recipe_id: Recipe ID
        session: Database session
        max_iterations: Maximum optimization iterations
        target_wiwnu_percent: Target WIWNU

    Returns:
        Optimization results
    """
    recipe = session.query(CMPRecipe).filter_by(id=recipe_id).first()
    if not recipe:
        raise ValueError(f"Recipe {recipe_id} not found")

    # Get current zone pressures
    zone_params = (
        session.query(CMPRecipeZoneParam)
        .filter_by(recipe_id=recipe_id)
        .order_by(CMPRecipeZoneParam.id)
        .all()
    )

    if not zone_params:
        raise ValueError(f"No zone parameters found for recipe {recipe_id}")

    original_pressures = [zp.pressure_psi for zp in zone_params]
    n_zones = len(zone_params)

    # Optimization objective (minimize WIWNU)
    def objective(pressures):
        # Simple uniformity model: WIWNU decreases with more balanced pressures
        pressure_std = np.std(pressures)
        pressure_mean = np.mean(pressures)

        # Predicted WIWNU (heuristic model)
        predicted_wiwnu = 2.0 + pressure_std * 0.5

        # Penalty for deviating too much from original mean
        mean_deviation_penalty = abs(pressure_mean - np.mean(original_pressures)) * 2.0

        cost = abs(predicted_wiwnu - target_wiwnu_percent) + mean_deviation_penalty
        return cost

    # Bounds (pressures within ±delta of original)
    delta = OPTIMIZATION_CONFIG["zone_pressure_delta_max_psi"]
    bounds = [(max(1.5, p - delta), min(5.0, p + delta)) for p in original_pressures]

    # Initial guess
    x0 = original_pressures

    # Optimize
    result = minimize(
        objective, x0, bounds=bounds, method="SLSQP", options={"maxiter": max_iterations}
    )

    optimized_pressures = result.x

    # Calculate predicted improvements
    original_wiwnu = 2.0 + np.std(original_pressures) * 0.5
    optimized_wiwnu = 2.0 + np.std(optimized_pressures) * 0.5

    improvement = (
        ((original_wiwnu - optimized_wiwnu) / original_wiwnu * 100) if original_wiwnu > 0 else 0.0
    )

    return {
        "recipe_id": recipe_id,
        "recipe_name": recipe.name,
        "original_zone_pressures": [float(p) for p in original_pressures],
        "optimized_zone_pressures": [float(p) for p in optimized_pressures],
        "original_predicted_wiwnu": float(original_wiwnu),
        "optimized_predicted_wiwnu": float(optimized_wiwnu),
        "improvement_percent": float(improvement),
        "iterations_used": result.nit,
        "success": bool(result.success),
        "message": result.message if hasattr(result, "message") else "Optimization complete",
    }

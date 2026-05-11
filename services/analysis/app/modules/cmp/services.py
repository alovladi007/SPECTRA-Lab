"""
CMP Module - Service Layer
Business logic orchestration for all CMP operations
"""

from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import and_
import logging

from app.modules.cmp.models import (
    CMPTool,
    CMPPlaten,
    CMPHead,
    CMPRecipe,
    CMPRun,
    CMPRunWafer,
    CMPSPCConfig,
    LayerType,
)
from app.modules.cmp.ingestion import (
    ingest_cmp_run_logs_from_csv,
    ingest_cmp_metrology_pre_from_csv,
    ingest_cmp_metrology_post_from_csv,
    ingest_cmp_consumables_from_csv,
    ingest_cmp_fdc_traces_from_csv,
)
from app.modules.cmp.analytics import (
    compute_run_level_metrics,
    compute_layer_summary,
    fit_preston_model_for_layer,
    predict_mrr_from_recipe,
    compute_spc_for_metric,
)
from app.modules.cmp.doe import generate_doe_plan, attach_run_to_doe, fit_response_surface_model
from app.modules.cmp.models_ml import train_cmp_anomaly_detector, score_run_anomaly
from app.modules.cmp.optimization import (
    suggest_recipe_for_target,
    optimize_zone_pressures_for_uniformity,
)
from app.modules.cmp.fdc_timeseries import extract_fdc_features_for_run
from app.modules.cmp.config import get_default_spc_config, calculate_spc_limits_from_target

logger = logging.getLogger(__name__)


# ============================================================================
# SPC Configuration Services
# ============================================================================


def create_or_update_cmp_spc_config(
    session: Session,
    tool_id: int,
    platen_id: int,
    metric_name: str,
    layer_type: str,
    config_params: Dict[str, Any],
    nominal_value: Optional[float] = None,
) -> CMPSPCConfig:
    """Create or update SPC configuration"""
    # Validate
    tool = session.query(CMPTool).filter_by(id=tool_id).first()
    if not tool:
        raise ValueError(f"Tool {tool_id} not found")

    platen = session.query(CMPPlaten).filter_by(id=platen_id, tool_id=tool_id).first()
    if not platen:
        raise ValueError(f"Platen {platen_id} not found for tool {tool_id}")

    # Get base config
    base_config = get_default_spc_config(metric_name, layer_type)
    merged_config = {**base_config, **config_params}

    # Calculate limits
    if nominal_value:
        limits = calculate_spc_limits_from_target(
            nominal_value,
            merged_config.get("tolerance_percent", 5.0),
            merged_config.get("warning_percent"),
        )
    else:
        limits = {
            "target": merged_config.get("target"),
            "ucl": merged_config.get("ucl"),
            "lcl": merged_config.get("lcl"),
            "warning_high": merged_config.get("warning_high"),
            "warning_low": merged_config.get("warning_low"),
        }

    # Check if exists
    existing = (
        session.query(CMPSPCConfig)
        .filter(
            and_(
                CMPSPCConfig.tool_id == tool_id,
                CMPSPCConfig.platen_id == platen_id,
                CMPSPCConfig.metric_name == metric_name,
                CMPSPCConfig.layer_type == LayerType(layer_type),
            )
        )
        .first()
    )

    if existing:
        existing.target_value = limits["target"]
        existing.ucl = limits["ucl"]
        existing.lcl = limits["lcl"]
        existing.warning_high = limits["warning_high"]
        existing.warning_low = limits["warning_low"]
        existing.window_size = merged_config.get("window_size", 50)
        existing.ruleset = merged_config.get("ruleset", "western_electric_basic")
        existing.is_active = True
        session.commit()
        return existing
    else:
        new_config = CMPSPCConfig(
            tool_id=tool_id,
            platen_id=platen_id,
            metric_name=metric_name,
            layer_type=LayerType(layer_type),
            target_value=limits["target"],
            ucl=limits["ucl"],
            lcl=limits["lcl"],
            warning_high=limits["warning_high"],
            warning_low=limits["warning_low"],
            window_size=merged_config.get("window_size", 50),
            ruleset=merged_config.get("ruleset", "western_electric_basic"),
            is_active=True,
        )
        session.add(new_config)
        session.commit()
        return new_config


def get_cmp_spc_config(
    session: Session, tool_id: int, platen_id: int, metric_name: str, layer_type: str
) -> Optional[Dict[str, Any]]:
    """Get SPC configuration"""
    config = (
        session.query(CMPSPCConfig)
        .filter(
            and_(
                CMPSPCConfig.tool_id == tool_id,
                CMPSPCConfig.platen_id == platen_id,
                CMPSPCConfig.metric_name == metric_name,
                CMPSPCConfig.layer_type == LayerType(layer_type),
                CMPSPCConfig.is_active == True,
            )
        )
        .first()
    )

    if not config:
        return None

    return {
        "id": config.id,
        "tool_id": config.tool_id,
        "platen_id": config.platen_id,
        "metric_name": config.metric_name,
        "layer_type": config.layer_type.value,
        "target_value": config.target_value,
        "ucl": config.ucl,
        "lcl": config.lcl,
        "warning_high": config.warning_high,
        "warning_low": config.warning_low,
        "window_size": config.window_size,
        "ruleset": config.ruleset,
        "is_active": config.is_active,
        "created_at": config.created_at,
        "updated_at": config.updated_at,
    }


# ============================================================================
# Run Analytics Services
# ============================================================================


def get_cmp_run_summary(run_id: int, session: Session) -> Dict[str, Any]:
    """Get comprehensive run summary"""
    run = session.query(CMPRun).filter_by(id=run_id).first()
    if not run:
        raise ValueError(f"Run {run_id} not found")

    # Compute metrics if not already done
    if run.mean_removal_nm is None:
        compute_run_level_metrics(run_id, session)
        session.refresh(run)

    # Get wafer details
    wafers = session.query(CMPRunWafer).filter_by(run_id=run_id).all()
    wafer_details = [
        {
            "wafer_id": w.wafer_id,
            "removal_nm": w.removal_nm,
            "wiwnu_percent": w.wiwnu_percent,
            "dishing_nm": w.dishing_nm,
            "erosion_nm": w.erosion_nm,
            "scratch_count": w.scratch_count,
            "defect_bin": w.defect_bin.value if w.defect_bin else "unknown",
        }
        for w in wafers
    ]

    # Check SPC status
    spc_violations = []
    spc_status = "unknown"

    if run.recipe:
        try:
            spc_data = compute_spc_for_metric(
                "removal_nm", run.tool_id, run.platen_id, run.recipe.layer_type.value, session
            )
            if spc_data["violations"]:
                spc_violations = [v["rule_name"] for v in spc_data["violations"]]
                spc_status = "out_of_control"
            else:
                spc_status = "in_control"
        except Exception as e:
            logger.warning(f"Error computing SPC: {e}")

    # Get anomaly score
    anomaly_score = None
    anomaly_probability = None
    try:
        anomaly_result = score_run_anomaly(run_id, session)
        anomaly_score = anomaly_result["anomaly_score"]
        anomaly_probability = anomaly_result["anomaly_probability"]
    except Exception as e:
        logger.warning(f"Error scoring anomaly: {e}")

    return {
        "run_id": run.id,
        "tool_name": run.tool.name if run.tool else None,
        "platen_name": run.platen.name if run.platen else None,
        "head_name": run.head.name if run.head else None,
        "recipe_name": run.recipe.name if run.recipe else None,
        "layer_type": run.recipe.layer_type.value if run.recipe else None,
        "lot_id": run.lot_id,
        "product_name": run.product_name,
        "wafer_count": run.wafer_count,
        "start_time": run.start_time,
        "end_time": run.end_time,
        "status": run.status.value,
        "operator_id": run.operator_id,
        "metrics": {
            "mean_removal_nm": run.mean_removal_nm,
            "std_removal_nm": run.std_removal_nm,
            "mean_wiwnu_percent": run.mean_wiwnu_percent,
            "mean_dishing_nm": run.mean_dishing_nm,
            "mean_erosion_nm": run.mean_erosion_nm,
            "total_defect_count": run.total_defect_count,
            "wafer_count": len(wafers),
        },
        "wafer_details": wafer_details,
        "spc_violations": spc_violations,
        "spc_status": spc_status,
        "anomaly_score": anomaly_score,
        "anomaly_probability": anomaly_probability,
        "pad_name": run.pad.name if run.pad else None,
        "slurry_name": run.slurry.name if run.slurry else None,
        "conditioner_name": run.conditioner.name if run.conditioner else None,
    }


def get_layer_dashboard(layer_type: str, session: Session, last_n: int = 100) -> Dict[str, Any]:
    """Get dashboard data for a layer"""
    summary = compute_layer_summary(layer_type, session, last_n)

    # Get tool/platen breakdown
    from app.modules.cmp.models import CMPRecipe

    runs = (
        session.query(CMPRun)
        .join(CMPRecipe)
        .filter(CMPRecipe.layer_type == LayerType(layer_type))
        .order_by(CMPRun.start_time.desc())
        .limit(last_n)
        .all()
    )

    tool_platen_stats = []
    for tool_id, platen_id in set((r.tool_id, r.platen_id) for r in runs):
        tool_runs = [r for r in runs if r.tool_id == tool_id and r.platen_id == platen_id]
        removals = [r.mean_removal_nm for r in tool_runs if r.mean_removal_nm]
        if removals:
            tool_platen_stats.append(
                {
                    "tool_id": tool_id,
                    "platen_id": platen_id,
                    "mean_removal": float(sum(removals) / len(removals)),
                    "run_count": len(tool_runs),
                }
            )

    return {
        "layer_type": layer_type,
        "last_n_runs": last_n,
        "mean_removal_nm": summary.get("mean_removal_nm"),
        "std_removal_nm": summary.get("std_removal_nm"),
        "mean_wiwnu_percent": summary.get("mean_wiwnu_percent"),
        "mean_dishing_nm": summary.get("mean_dishing_nm"),
        "mean_erosion_nm": summary.get("mean_erosion_nm"),
        "tool_platen_stats": tool_platen_stats,
        "pad_age_trends": [],
        "slurry_age_trends": [],
        "spc_in_control": 0,
        "spc_warning": 0,
        "spc_out_of_control": 0,
        "recent_run_ids": [r.id for r in runs[:20]],
    }


# Wrapper functions for all modules
ingest_run_log_csv = ingest_cmp_run_logs_from_csv
ingest_metrology_pre_csv = ingest_cmp_metrology_pre_from_csv
ingest_metrology_post_csv = ingest_cmp_metrology_post_from_csv
ingest_consumables_csv = ingest_cmp_consumables_from_csv
ingest_fdc_csv = ingest_cmp_fdc_traces_from_csv
train_preston_model = fit_preston_model_for_layer
predict_mrr = predict_mrr_from_recipe
get_spc_chart = compute_spc_for_metric
create_doe_plan = generate_doe_plan
attach_doe_run = attach_run_to_doe
train_response_surface = fit_response_surface_model
train_anomaly_model = train_cmp_anomaly_detector
predict_anomaly = score_run_anomaly
optimize_recipe = suggest_recipe_for_target
optimize_zones = optimize_zone_pressures_for_uniformity
extract_fdc_features = extract_fdc_features_for_run

"""
PVD Module - Business Logic Services
Service layer for PVD analytics, SPC management, and ML operations
"""

from typing import Dict, Any, Optional, List
from sqlalchemy.orm import Session
from sqlalchemy import and_
import logging
from datetime import datetime

from app.modules.pvd.models import PVDTool, PVDChamber, PVDRun, PVDSPCConfig
from app.modules.pvd.analytics import (
    compute_run_thickness_summary,
    compute_run_sheet_res_summary,
    compute_run_stress_summary,
    compute_run_adhesion_summary,
    compute_run_deposition_rate,
    compute_spc_for_metric,
    train_simple_fault_classifier,
    predict_fault_likelihood_for_run,
)
from app.modules.pvd.config import (
    get_spc_config_for_metric,
    calculate_spc_limits_from_config,
    load_spc_overrides,
    apply_spc_overrides,
)

logger = logging.getLogger(__name__)


# ============================================================================
# SPC Configuration Services
# ============================================================================


def create_or_update_spc_config(
    session: Session,
    tool_id: int,
    chamber_id: int,
    metric_name: str,
    config_params: Dict[str, Any],
    nominal_value: Optional[float] = None,
) -> PVDSPCConfig:
    """
    Create or update SPC configuration for a specific tool/chamber/metric combination.

    Args:
        session: Database session
        tool_id: PVD tool ID
        chamber_id: PVD chamber ID
        metric_name: Name of the metric (e.g., "thickness_nm", "uniformity_percent")
        config_params: Configuration parameters dict with keys:
            - target (optional): Target value
            - ucl (optional): Upper control limit
            - lcl (optional): Lower control limit
            - warning_high (optional): Upper warning limit
            - warning_low (optional): Lower warning limit
            - window_size: Number of points for SPC window
            - ruleset: SPC ruleset name (e.g., "western_electric_basic")
        nominal_value: Nominal/recipe value for calculating percentage-based limits

    Returns:
        PVDSPCConfig instance (created or updated)

    Raises:
        ValueError: If tool or chamber not found, or if config params invalid
    """
    # Validate tool exists
    tool = session.query(PVDTool).filter_by(id=tool_id).first()
    if not tool:
        raise ValueError(f"Tool ID {tool_id} not found")

    # Validate chamber exists and belongs to tool
    chamber = session.query(PVDChamber).filter_by(id=chamber_id, tool_id=tool_id).first()
    if not chamber:
        raise ValueError(f"Chamber ID {chamber_id} not found for tool {tool_id}")

    # Get base config for metric
    base_config = get_spc_config_for_metric(metric_name)

    # Apply user overrides
    merged_config = apply_spc_overrides(base_config, config_params)

    # Calculate limits if nominal value provided
    limits = None
    if nominal_value is not None:
        limits = calculate_spc_limits_from_config(merged_config, nominal_value)
    else:
        # Use direct values from config
        limits = {
            "target": merged_config.get("target"),
            "ucl": merged_config.get("ucl"),
            "lcl": merged_config.get("lcl"),
            "warning_high": merged_config.get("warning_high"),
            "warning_low": merged_config.get("warning_low"),
        }

    # Check if config already exists
    existing = (
        session.query(PVDSPCConfig)
        .filter(
            and_(
                PVDSPCConfig.tool_id == tool_id,
                PVDSPCConfig.chamber_id == chamber_id,
                PVDSPCConfig.metric_name == metric_name,
            )
        )
        .first()
    )

    if existing:
        # Update existing config
        existing.target_value = limits["target"]
        existing.ucl = limits["ucl"]
        existing.lcl = limits["lcl"]
        existing.warning_high = limits["warning_high"]
        existing.warning_low = limits["warning_low"]
        existing.window_size = merged_config.get("window_size", 50)
        existing.ruleset = merged_config.get("ruleset", "western_electric_basic")
        existing.is_active = True
        session.commit()
        logger.info(f"Updated SPC config for {metric_name} on tool {tool_id}, chamber {chamber_id}")
        return existing
    else:
        # Create new config
        new_config = PVDSPCConfig(
            tool_id=tool_id,
            chamber_id=chamber_id,
            metric_name=metric_name,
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
        logger.info(f"Created SPC config for {metric_name} on tool {tool_id}, chamber {chamber_id}")
        return new_config


def get_spc_config(
    session: Session, tool_id: int, chamber_id: int, metric_name: str
) -> Optional[Dict[str, Any]]:
    """
    Retrieve SPC configuration for a specific tool/chamber/metric.

    Args:
        session: Database session
        tool_id: PVD tool ID
        chamber_id: PVD chamber ID
        metric_name: Name of the metric

    Returns:
        Dictionary with SPC configuration, or None if not found
        Format:
        {
            "id": int,
            "tool_id": int,
            "chamber_id": int,
            "metric_name": str,
            "target_value": float,
            "ucl": float,
            "lcl": float,
            "warning_high": float,
            "warning_low": float,
            "window_size": int,
            "ruleset": str,
            "is_active": bool,
            "created_at": datetime,
            "updated_at": datetime
        }
    """
    config = (
        session.query(PVDSPCConfig)
        .filter(
            and_(
                PVDSPCConfig.tool_id == tool_id,
                PVDSPCConfig.chamber_id == chamber_id,
                PVDSPCConfig.metric_name == metric_name,
                PVDSPCConfig.is_active == True,
            )
        )
        .first()
    )

    if not config:
        logger.warning(
            f"No active SPC config found for {metric_name} on tool {tool_id}, chamber {chamber_id}"
        )
        return None

    return {
        "id": config.id,
        "tool_id": config.tool_id,
        "chamber_id": config.chamber_id,
        "metric_name": config.metric_name,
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


def list_spc_configs(
    session: Session,
    tool_id: Optional[int] = None,
    chamber_id: Optional[int] = None,
    metric_name: Optional[str] = None,
    active_only: bool = True,
) -> List[Dict[str, Any]]:
    """
    List SPC configurations with optional filtering.

    Args:
        session: Database session
        tool_id: Optional filter by tool ID
        chamber_id: Optional filter by chamber ID
        metric_name: Optional filter by metric name
        active_only: If True, only return active configs

    Returns:
        List of SPC configuration dictionaries
    """
    query = session.query(PVDSPCConfig)

    if tool_id is not None:
        query = query.filter(PVDSPCConfig.tool_id == tool_id)
    if chamber_id is not None:
        query = query.filter(PVDSPCConfig.chamber_id == chamber_id)
    if metric_name is not None:
        query = query.filter(PVDSPCConfig.metric_name == metric_name)
    if active_only:
        query = query.filter(PVDSPCConfig.is_active == True)

    configs = query.all()

    return [
        {
            "id": cfg.id,
            "tool_id": cfg.tool_id,
            "chamber_id": cfg.chamber_id,
            "metric_name": cfg.metric_name,
            "target_value": cfg.target_value,
            "ucl": cfg.ucl,
            "lcl": cfg.lcl,
            "warning_high": cfg.warning_high,
            "warning_low": cfg.warning_low,
            "window_size": cfg.window_size,
            "ruleset": cfg.ruleset,
            "is_active": cfg.is_active,
            "created_at": cfg.created_at,
            "updated_at": cfg.updated_at,
        }
        for cfg in configs
    ]


def deactivate_spc_config(
    session: Session, tool_id: int, chamber_id: int, metric_name: str
) -> bool:
    """
    Deactivate an SPC configuration (soft delete).

    Args:
        session: Database session
        tool_id: PVD tool ID
        chamber_id: PVD chamber ID
        metric_name: Name of the metric

    Returns:
        True if config was deactivated, False if not found
    """
    config = (
        session.query(PVDSPCConfig)
        .filter(
            and_(
                PVDSPCConfig.tool_id == tool_id,
                PVDSPCConfig.chamber_id == chamber_id,
                PVDSPCConfig.metric_name == metric_name,
            )
        )
        .first()
    )

    if not config:
        return False

    config.is_active = False
    session.commit()
    logger.info(f"Deactivated SPC config for {metric_name} on tool {tool_id}, chamber {chamber_id}")
    return True


# ============================================================================
# Run Analytics Services
# ============================================================================


def get_run_analytics(
    session: Session,
    run_id: int,
    include_thickness: bool = True,
    include_sheet_res: bool = True,
    include_stress: bool = True,
    include_adhesion: bool = True,
    include_deposition_rate: bool = True,
    include_fault_likelihood: bool = True,
) -> Dict[str, Any]:
    """
    Get comprehensive analytics for a specific PVD run.

    Args:
        session: Database session
        run_id: PVD run ID
        include_thickness: Include thickness summary
        include_sheet_res: Include sheet resistance summary
        include_stress: Include stress summary
        include_adhesion: Include adhesion test summary
        include_deposition_rate: Include deposition rate calculation
        include_fault_likelihood: Include ML fault prediction

    Returns:
        Dictionary with analytics results:
        {
            "run_id": int,
            "thickness_summary": {...} or None,
            "sheet_res_summary": {...} or None,
            "stress_summary": {...} or None,
            "adhesion_summary": {...} or None,
            "deposition_rate": {...} or None,
            "fault_likelihood": {...} or None
        }

    Raises:
        ValueError: If run not found
    """
    # Verify run exists
    run = session.query(PVDRun).filter_by(id=run_id).first()
    if not run:
        raise ValueError(f"Run ID {run_id} not found")

    result = {"run_id": run_id}

    # Compute thickness summary
    if include_thickness:
        try:
            result["thickness_summary"] = compute_run_thickness_summary(run_id, session)
        except Exception as e:
            logger.error(f"Error computing thickness summary for run {run_id}: {e}")
            result["thickness_summary"] = None

    # Compute sheet resistance summary
    if include_sheet_res:
        try:
            result["sheet_res_summary"] = compute_run_sheet_res_summary(run_id, session)
        except Exception as e:
            logger.error(f"Error computing sheet res summary for run {run_id}: {e}")
            result["sheet_res_summary"] = None

    # Compute stress summary
    if include_stress:
        try:
            result["stress_summary"] = compute_run_stress_summary(run_id, session)
        except Exception as e:
            logger.error(f"Error computing stress summary for run {run_id}: {e}")
            result["stress_summary"] = None

    # Compute adhesion summary
    if include_adhesion:
        try:
            result["adhesion_summary"] = compute_run_adhesion_summary(run_id, session)
        except Exception as e:
            logger.error(f"Error computing adhesion summary for run {run_id}: {e}")
            result["adhesion_summary"] = None

    # Compute deposition rate
    if include_deposition_rate:
        try:
            result["deposition_rate"] = compute_run_deposition_rate(run_id, session)
        except Exception as e:
            logger.error(f"Error computing deposition rate for run {run_id}: {e}")
            result["deposition_rate"] = None

    # Predict fault likelihood
    if include_fault_likelihood:
        try:
            result["fault_likelihood"] = predict_fault_likelihood_for_run(run_id, session)
        except Exception as e:
            logger.error(f"Error predicting fault likelihood for run {run_id}: {e}")
            result["fault_likelihood"] = None

    return result


def get_recent_runs(
    session: Session,
    tool_id: Optional[int] = None,
    chamber_id: Optional[int] = None,
    recipe_id: Optional[int] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Get recent PVD runs with optional filtering.

    Args:
        session: Database session
        tool_id: Optional filter by tool ID
        chamber_id: Optional filter by chamber ID
        recipe_id: Optional filter by recipe ID
        limit: Maximum number of runs to return

    Returns:
        List of run dictionaries with basic info
    """
    query = session.query(PVDRun).order_by(PVDRun.start_time.desc())

    if tool_id is not None:
        query = query.filter(PVDRun.tool_id == tool_id)
    if chamber_id is not None:
        query = query.filter(PVDRun.chamber_id == chamber_id)
    if recipe_id is not None:
        query = query.filter(PVDRun.recipe_id == recipe_id)

    runs = query.limit(limit).all()

    return [
        {
            "id": run.id,
            "tool_id": run.tool_id,
            "chamber_id": run.chamber_id,
            "recipe_id": run.recipe_id,
            "lot_id": run.lot_id,
            "wafer_count": run.wafer_count,
            "product_name": run.product_name,
            "device_layer": run.device_layer,
            "start_time": run.start_time,
            "end_time": run.end_time,
            "status": run.status.value,
            "operator_id": run.operator_id,
        }
        for run in runs
    ]


# ============================================================================
# SPC Chart Services
# ============================================================================


def get_chamber_recent_spc(
    session: Session,
    tool_id: int,
    chamber_id: int,
    metric_name: str,
    window_size: int = 50,
    use_stored_config: bool = True,
) -> Dict[str, Any]:
    """
    Get recent SPC chart data for a chamber and metric.

    Args:
        session: Database session
        tool_id: PVD tool ID
        chamber_id: PVD chamber ID
        metric_name: Name of metric (e.g., "thickness_nm", "uniformity_percent")
        window_size: Number of recent runs to include
        use_stored_config: If True, use stored SPC config; if False, use defaults

    Returns:
        Dictionary with SPC chart data:
        {
            "metric_name": str,
            "tool_id": int,
            "chamber_id": int,
            "run_ids": List[int],
            "timestamps": List[datetime],
            "values": List[float],
            "target": float,
            "ucl": float,
            "lcl": float,
            "warning_high": float,
            "warning_low": float,
            "violations": List[Dict],
            "cpk": float or None,
            "window_size": int
        }

    Raises:
        ValueError: If tool or chamber not found
    """
    # Validate tool exists
    tool = session.query(PVDTool).filter_by(id=tool_id).first()
    if not tool:
        raise ValueError(f"Tool ID {tool_id} not found")

    # Validate chamber exists
    chamber = session.query(PVDChamber).filter_by(id=chamber_id, tool_id=tool_id).first()
    if not chamber:
        raise ValueError(f"Chamber ID {chamber_id} not found for tool {tool_id}")

    # Get SPC configuration if requested
    spc_config = None
    if use_stored_config:
        spc_config = get_spc_config(session, tool_id, chamber_id, metric_name)

    # Compute SPC chart
    try:
        spc_result = compute_spc_for_metric(
            metric_name=metric_name,
            tool_id=tool_id,
            chamber_id=chamber_id,
            session=session,
            window=window_size,
            spc_config=spc_config,
        )
    except Exception as e:
        logger.error(
            f"Error computing SPC for {metric_name} on tool {tool_id}, chamber {chamber_id}: {e}"
        )
        raise

    return spc_result


def get_multi_metric_spc(
    session: Session, tool_id: int, chamber_id: int, metric_names: List[str], window_size: int = 50
) -> Dict[str, Dict[str, Any]]:
    """
    Get SPC charts for multiple metrics at once.

    Args:
        session: Database session
        tool_id: PVD tool ID
        chamber_id: PVD chamber ID
        metric_names: List of metric names
        window_size: Number of recent runs to include

    Returns:
        Dictionary mapping metric names to their SPC chart data
        {
            "thickness_nm": {...},
            "uniformity_percent": {...},
            ...
        }
    """
    results = {}

    for metric_name in metric_names:
        try:
            results[metric_name] = get_chamber_recent_spc(
                session=session,
                tool_id=tool_id,
                chamber_id=chamber_id,
                metric_name=metric_name,
                window_size=window_size,
            )
        except Exception as e:
            logger.error(f"Error getting SPC for {metric_name}: {e}")
            results[metric_name] = {"error": str(e)}

    return results


# ============================================================================
# Machine Learning Services
# ============================================================================


def train_fault_classifier(session: Session, min_samples: int = 30) -> Dict[str, Any]:
    """
    Train ML fault classifier on all available run data.

    Args:
        session: Database session
        min_samples: Minimum number of samples required for training

    Returns:
        Dictionary with training results:
        {
            "model_path": str,
            "n_samples": int,
            "n_features": int,
            "accuracy": float,
            "precision": float,
            "recall": float,
            "f1_score": float,
            "confusion_matrix": List[List[int]],
            "feature_importance": Dict[str, float]
        }

    Raises:
        ValueError: If insufficient data for training
    """
    # Check if we have enough data
    run_count = session.query(PVDRun).count()
    if run_count < min_samples:
        raise ValueError(
            f"Insufficient data for training. Need at least {min_samples} runs, found {run_count}"
        )

    logger.info(f"Starting fault classifier training with {run_count} runs")

    try:
        training_results = train_simple_fault_classifier(session)
        logger.info(
            f"Fault classifier training complete. Accuracy: {training_results.get('accuracy', 'N/A')}"
        )
        return training_results
    except Exception as e:
        logger.error(f"Error training fault classifier: {e}")
        raise


def predict_run_fault_likelihood(session: Session, run_id: int) -> Dict[str, Any]:
    """
    Predict fault likelihood for a specific run.

    Args:
        session: Database session
        run_id: PVD run ID

    Returns:
        Dictionary with prediction results:
        {
            "run_id": int,
            "fault_probability": float,
            "is_fault_predicted": bool,
            "model_path": str
        }

    Raises:
        ValueError: If run not found or model not trained
    """
    # Verify run exists
    run = session.query(PVDRun).filter_by(id=run_id).first()
    if not run:
        raise ValueError(f"Run ID {run_id} not found")

    try:
        prediction = predict_fault_likelihood_for_run(run_id, session)
        return prediction
    except FileNotFoundError:
        raise ValueError("Fault classifier model not found. Please train the model first.")
    except Exception as e:
        logger.error(f"Error predicting fault for run {run_id}: {e}")
        raise


# ============================================================================
# Data Ingestion Services
# ============================================================================


def ingest_run_log_csv(session: Session, csv_path: str) -> Dict[str, Any]:
    """
    Service wrapper for CSV run log ingestion.

    Args:
        session: Database session
        csv_path: Path to CSV file

    Returns:
        Dictionary with ingestion statistics

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If CSV schema is invalid
    """
    from app.modules.pvd.ingestion import ingest_pvd_run_log_from_csv

    logger.info(f"Ingesting run log from: {csv_path}")
    try:
        stats = ingest_pvd_run_log_from_csv(csv_path, session)
        logger.info(f"Run log ingestion complete: {stats}")
        return stats
    except Exception as e:
        logger.error(f"Error ingesting run log from {csv_path}: {e}")
        raise


def ingest_measurements_csv(session: Session, csv_path: str) -> Dict[str, Any]:
    """
    Service wrapper for CSV measurements ingestion.

    Args:
        session: Database session
        csv_path: Path to CSV file

    Returns:
        Dictionary with ingestion statistics

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If CSV schema is invalid
    """
    from app.modules.pvd.ingestion import ingest_pvd_measurements_from_csv

    logger.info(f"Ingesting measurements from: {csv_path}")
    try:
        stats = ingest_pvd_measurements_from_csv(csv_path, session)
        logger.info(f"Measurements ingestion complete: {stats}")
        return stats
    except Exception as e:
        logger.error(f"Error ingesting measurements from {csv_path}: {e}")
        raise

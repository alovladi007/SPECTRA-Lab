"""
PVD Module - Data Ingestion
CSV parsers and data loading pipelines
"""

import pandas as pd
import json
from datetime import datetime
from typing import Dict, Any, Optional
from sqlalchemy.orm import Session
import logging

from app.modules.pvd.models import (
    PVDTool,
    PVDChamber,
    PVDRecipe,
    PVDRun,
    PVDRunStep,
    PVDFilmMeasurement,
    ToolType,
    ChamberType,
    RunStatus,
    AdhesionResult,
)
from app.modules.pvd.config import INGESTION_CONFIG

logger = logging.getLogger(__name__)


# ============================================================================
# Utility Functions
# ============================================================================


def parse_datetime(date_str: str) -> datetime:
    """
    Parse datetime string using multiple format attempts.

    Args:
        date_str: Date string to parse

    Returns:
        Parsed datetime object

    Raises:
        ValueError: If no format matches
    """
    for fmt in INGESTION_CONFIG["date_formats"]:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue

    # Try pandas parsing as fallback
    try:
        return pd.to_datetime(date_str)
    except:
        raise ValueError(f"Could not parse datetime: {date_str}")


def get_or_create_tool(
    session: Session,
    tool_name: str,
    oem: str = "Unknown",
    model: str = "Unknown",
    tool_type: ToolType = ToolType.SPUTTER_CLUSTER,
) -> PVDTool:
    """
    Get existing tool or create new one.

    Args:
        session: Database session
        tool_name: Tool name
        oem: OEM manufacturer
        model: Tool model
        tool_type: Type of PVD tool

    Returns:
        PVDTool instance
    """
    tool = session.query(PVDTool).filter_by(name=tool_name).first()

    if tool is None:
        tool = PVDTool(name=tool_name, oem=oem, model=model, tool_type=tool_type)
        session.add(tool)
        session.flush()
        logger.info(f"Created new tool: {tool_name}")

    return tool


def get_or_create_chamber(
    session: Session,
    tool: PVDTool,
    chamber_name: str,
    chamber_type: ChamberType = ChamberType.METAL_SPUTTER,
) -> PVDChamber:
    """
    Get existing chamber or create new one.

    Args:
        session: Database session
        tool: Parent PVDTool instance
        chamber_name: Chamber name
        chamber_type: Type of chamber

    Returns:
        PVDChamber instance
    """
    chamber = session.query(PVDChamber).filter_by(tool_id=tool.id, name=chamber_name).first()

    if chamber is None:
        chamber = PVDChamber(tool_id=tool.id, name=chamber_name, chamber_type=chamber_type)
        session.add(chamber)
        session.flush()
        logger.info(f"Created new chamber: {chamber_name} for tool {tool.name}")

    return chamber


def get_or_create_recipe(
    session: Session, chamber: PVDChamber, recipe_name: str, film_name: str, **recipe_params
) -> PVDRecipe:
    """
    Get existing recipe or create new one.

    Args:
        session: Database session
        chamber: Parent PVDChamber instance
        recipe_name: Recipe name
        film_name: Film/material name
        **recipe_params: Additional recipe parameters

    Returns:
        PVDRecipe instance
    """
    recipe = session.query(PVDRecipe).filter_by(chamber_id=chamber.id, name=recipe_name).first()

    if recipe is None:
        recipe = PVDRecipe(
            chamber_id=chamber.id, name=recipe_name, film_name=film_name, **recipe_params
        )
        session.add(recipe)
        session.flush()
        logger.info(f"Created new recipe: {recipe_name}")

    return recipe


# ============================================================================
# Main Ingestion Functions
# ============================================================================


def ingest_pvd_run_log_from_csv(path: str, session: Session) -> Dict[str, Any]:
    """
    Ingest PVD run logs from CSV file.

    CSV Schema:
        - tool_name: str
        - chamber_name: str
        - recipe_name: str
        - lot_id: str
        - wafer_count: int
        - product_name: str
        - device_layer: str
        - start_time: datetime str
        - end_time: datetime str
        - operator_id: str
        - status: str (completed, aborted, hold)
        - notes: str
        - steps_json: JSON string with step data

    Args:
        path: Path to CSV file
        session: SQLAlchemy session

    Returns:
        Dictionary with ingestion summary

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If CSV schema is invalid
    """
    logger.info(f"Starting ingestion from: {path}")

    # Read CSV
    try:
        df = pd.read_csv(path, encoding=INGESTION_CONFIG["encoding"])
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found: {path}")

    # Validate required columns
    required_cols = [
        "tool_name",
        "chamber_name",
        "recipe_name",
        "lot_id",
        "wafer_count",
        "start_time",
        "end_time",
        "operator_id",
        "status",
        "steps_json",
    ]
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Tracking counters
    stats = {
        "tools_created": 0,
        "tools_existing": 0,
        "chambers_created": 0,
        "chambers_existing": 0,
        "recipes_created": 0,
        "recipes_existing": 0,
        "runs_created": 0,
        "steps_created": 0,
    }

    # Process each row
    for idx, row in df.iterrows():
        logger.info(f"Processing row {idx + 1}/{len(df)}: Lot {row['lot_id']}")

        # Get or create tool
        tool_count_before = session.query(PVDTool).count()
        tool = get_or_create_tool(
            session,
            tool_name=row["tool_name"],
            oem="Applied Materials",  # Could be in CSV if needed
            model="Endura",  # Could be in CSV if needed
            tool_type=ToolType.SPUTTER_CLUSTER,
        )
        if session.query(PVDTool).count() > tool_count_before:
            stats["tools_created"] += 1
        else:
            stats["tools_existing"] += 1

        # Get or create chamber
        chamber_count_before = session.query(PVDChamber).count()
        # Infer chamber type from recipe name
        chamber_type = (
            ChamberType.BARRIER
            if "barrier" in row["recipe_name"].lower()
            else ChamberType.METAL_SPUTTER
        )
        chamber = get_or_create_chamber(
            session, tool=tool, chamber_name=row["chamber_name"], chamber_type=chamber_type
        )
        if session.query(PVDChamber).count() > chamber_count_before:
            stats["chambers_created"] += 1
        else:
            stats["chambers_existing"] += 1

        # Get or create recipe
        recipe_count_before = session.query(PVDRecipe).count()
        # Extract film name from recipe name (simplified)
        film_name = (
            row["recipe_name"].split("_")[0] if "_" in row["recipe_name"] else row["recipe_name"]
        )
        recipe = get_or_create_recipe(
            session,
            chamber=chamber,
            recipe_name=row["recipe_name"],
            film_name=film_name,
            description=f"Recipe for {film_name}",
        )
        if session.query(PVDRecipe).count() > recipe_count_before:
            stats["recipes_created"] += 1
        else:
            stats["recipes_existing"] += 1

        # Parse timestamps
        start_time = parse_datetime(row["start_time"])
        end_time = parse_datetime(row["end_time"]) if pd.notna(row["end_time"]) else None

        # Create run
        run = PVDRun(
            tool_id=tool.id,
            chamber_id=chamber.id,
            recipe_id=recipe.id,
            lot_id=row["lot_id"],
            wafer_count=int(row["wafer_count"]),
            product_name=row.get("product_name"),
            device_layer=row.get("device_layer"),
            start_time=start_time,
            end_time=end_time,
            operator_id=row.get("operator_id"),
            status=RunStatus(row["status"]),
            notes=row.get("notes"),
        )
        session.add(run)
        session.flush()
        stats["runs_created"] += 1
        logger.info(f"Created run ID {run.id} for lot {row['lot_id']}")

        # Parse and create steps
        if pd.notna(row["steps_json"]):
            try:
                steps_data = json.loads(row["steps_json"])

                for step_data in steps_data:
                    step = PVDRunStep(
                        run_id=run.id,
                        step_index=step_data["step_index"],
                        step_name=step_data["step_name"],
                        time_s=step_data.get("time_s"),
                        power_w=step_data.get("power_w"),
                        pressure_mtorr=step_data.get("pressure_mtorr"),
                        argon_flow_sccm=step_data.get("argon_flow_sccm"),
                        reactive_gas_flow_sccm=step_data.get("reactive_gas_flow_sccm"),
                        bias_voltage_v=step_data.get("bias_voltage_v"),
                        substrate_temp_c=step_data.get("substrate_temp_c"),
                    )
                    session.add(step)
                    stats["steps_created"] += 1

            except json.JSONDecodeError as e:
                logger.warning(f"Could not parse steps_json for row {idx}: {e}")

    # Commit all changes
    session.commit()

    logger.info("Ingestion complete!")
    logger.info(f"Summary: {stats}")

    return stats


def ingest_pvd_measurements_from_csv(path: str, session: Session) -> Dict[str, Any]:
    """
    Ingest PVD film measurements from CSV file.

    CSV Schema:
        - lot_id: str
        - tool_name: str
        - chamber_name: str
        - recipe_name: str
        - run_start_time: datetime str
        - wafer_id: str
        - site_id: str
        - radius_mm: float
        - theta_deg: float
        - thickness_nm: float
        - sheet_res_ohm_per_sq: float
        - stress_mpa: float
        - defect_density_per_cm2: float
        - adhesion_result: str (pass/fail)
        - adhesion_value_n_per_cm: float
        - measurement_tool: str
        - measurement_time: datetime str

    Args:
        path: Path to CSV file
        session: SQLAlchemy session

    Returns:
        Dictionary with ingestion summary

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If CSV schema is invalid or matching run not found
    """
    logger.info(f"Starting measurement ingestion from: {path}")

    # Read CSV
    try:
        df = pd.read_csv(path, encoding=INGESTION_CONFIG["encoding"])
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found: {path}")

    # Validate required columns
    required_cols = [
        "lot_id",
        "tool_name",
        "chamber_name",
        "recipe_name",
        "run_start_time",
        "wafer_id",
        "site_id",
    ]
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    stats = {"measurements_created": 0, "runs_matched": set(), "runs_not_found": set()}

    # Process each measurement
    for idx, row in df.iterrows():
        logger.debug(
            f"Processing measurement {idx + 1}/{len(df)}: {row['lot_id']}/{row['wafer_id']}/{row['site_id']}"
        )

        # Find matching run
        start_time = parse_datetime(row["run_start_time"])

        # Look up tool and chamber
        tool = session.query(PVDTool).filter_by(name=row["tool_name"]).first()
        if not tool:
            logger.warning(f"Tool {row['tool_name']} not found, skipping measurement")
            stats["runs_not_found"].add(f"{row['lot_id']}")
            continue

        chamber = (
            session.query(PVDChamber).filter_by(tool_id=tool.id, name=row["chamber_name"]).first()
        )
        if not chamber:
            logger.warning(f"Chamber {row['chamber_name']} not found, skipping measurement")
            stats["runs_not_found"].add(f"{row['lot_id']}")
            continue

        recipe = (
            session.query(PVDRecipe)
            .filter_by(chamber_id=chamber.id, name=row["recipe_name"])
            .first()
        )
        if not recipe:
            logger.warning(f"Recipe {row['recipe_name']} not found, skipping measurement")
            stats["runs_not_found"].add(f"{row['lot_id']}")
            continue

        # Find run matching lot, tool, chamber, recipe, and approximate start time
        run = (
            session.query(PVDRun)
            .filter_by(
                lot_id=row["lot_id"], tool_id=tool.id, chamber_id=chamber.id, recipe_id=recipe.id
            )
            .filter(PVDRun.start_time == start_time)
            .first()
        )

        if not run:
            logger.warning(f"No run found for lot {row['lot_id']} with matching criteria")
            stats["runs_not_found"].add(f"{row['lot_id']}")
            continue

        stats["runs_matched"].add(run.id)

        # Parse measurement time
        meas_time = (
            parse_datetime(row["measurement_time"])
            if pd.notna(row.get("measurement_time"))
            else None
        )

        # Create measurement
        measurement = PVDFilmMeasurement(
            run_id=run.id,
            wafer_id=row["wafer_id"],
            site_id=row["site_id"],
            radius_mm=row.get("radius_mm"),
            theta_deg=row.get("theta_deg"),
            thickness_nm=row.get("thickness_nm"),
            sheet_res_ohm_per_sq=row.get("sheet_res_ohm_per_sq"),
            stress_mpa=row.get("stress_mpa"),
            defect_density_per_cm2=row.get("defect_density_per_cm2"),
            adhesion_result=AdhesionResult(row.get("adhesion_result", "not_tested").lower()),
            adhesion_value_n_per_cm=row.get("adhesion_value_n_per_cm"),
            measurement_tool=row.get("measurement_tool"),
            measurement_time=meas_time,
        )
        session.add(measurement)
        stats["measurements_created"] += 1

    # Commit all changes
    session.commit()

    logger.info("Measurement ingestion complete!")
    logger.info(f"Measurements created: {stats['measurements_created']}")
    logger.info(f"Unique runs matched: {len(stats['runs_matched'])}")
    if stats["runs_not_found"]:
        logger.warning(f"Runs not found for lots: {stats['runs_not_found']}")

    return {
        "measurements_created": stats["measurements_created"],
        "runs_matched": len(stats["runs_matched"]),
        "runs_not_found": list(stats["runs_not_found"]),
    }

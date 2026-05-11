"""
CMP Module - Data Ingestion Pipelines
CSV parsers and data loaders for CMP process data
"""

import pandas as pd
import json
from datetime import datetime
from typing import Dict, Any
from sqlalchemy.orm import Session
import logging

from app.modules.cmp.models import (
    CMPTool,
    CMPPlaten,
    CMPHead,
    CMPHeadZone,
    CMPSlurry,
    CMPPad,
    CMPConditioner,
    CMPRecipe,
    CMPRecipeZoneParam,
    CMPRun,
    CMPRunWafer,
    CMPRunSiteMeasurement,
    CMPFdcTrace,
    ToolType,
    PlatenRole,
    CarrierType,
    ZoneType,
    SlurryType,
    PadType,
    LayerType,
    RunStatus,
    DefectBin,
    FdcSignalType,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Helper Functions
# ============================================================================


def get_or_create_tool(
    session: Session,
    tool_name: str,
    oem: str = "Unknown",
    model: str = "Unknown",
    tool_type: ToolType = ToolType.POLISHER,
) -> CMPTool:
    """Get or create CMP tool"""
    tool = session.query(CMPTool).filter_by(name=tool_name).first()
    if not tool:
        tool = CMPTool(name=tool_name, oem=oem, model=model, tool_type=tool_type)
        session.add(tool)
        session.flush()
    return tool


def get_or_create_platen(
    session: Session, tool: CMPTool, platen_name: str, role: PlatenRole = PlatenRole.BULK
) -> CMPPlaten:
    """Get or create platen"""
    platen = session.query(CMPPlaten).filter_by(tool_id=tool.id, name=platen_name).first()
    if not platen:
        platen = CMPPlaten(tool_id=tool.id, name=platen_name, platen_role=role, diameter_mm=600)
        session.add(platen)
        session.flush()
    return platen


def get_or_create_head(
    session: Session,
    tool: CMPTool,
    head_name: str,
    carrier_type: CarrierType = CarrierType.MULTI_ZONE,
) -> CMPHead:
    """Get or create head"""
    head = session.query(CMPHead).filter_by(tool_id=tool.id, name=head_name).first()
    if not head:
        head = CMPHead(
            tool_id=tool.id, name=head_name, carrier_type=carrier_type, wafer_diameter_mm=300
        )
        session.add(head)
        session.flush()

        # Create default zones
        for zone_idx, zone_type in enumerate([ZoneType.CENTER, ZoneType.MIDDLE, ZoneType.EDGE]):
            zone = CMPHeadZone(
                head_id=head.id, zone_index=zone_idx, zone_type=zone_type, area_fraction=0.33
            )
            session.add(zone)
        session.flush()
    return head


# ============================================================================
# Run Log Ingestion
# ============================================================================


def ingest_cmp_run_logs_from_csv(path: str, session: Session) -> Dict[str, Any]:
    """
    Ingest CMP run logs from CSV

    Args:
        path: Path to CSV file
        session: Database session

    Returns:
        Dictionary with ingestion statistics
    """
    df = pd.read_csv(path)

    stats = {
        "tools_created": 0,
        "tools_existing": 0,
        "platens_created": 0,
        "heads_created": 0,
        "slurries_created": 0,
        "pads_created": 0,
        "conditioners_created": 0,
        "recipes_created": 0,
        "runs_created": 0,
        "total_processed": len(df),
    }

    for idx, row in df.iterrows():
        # Get or create equipment
        tool = get_or_create_tool(session, row["tool_name"])
        platen = get_or_create_platen(session, tool, row["platen_name"])
        head = get_or_create_head(session, tool, row["head_name"])

        # Get or create consumables
        slurry = session.query(CMPSlurry).filter_by(name=row["slurry_name"]).first()
        if not slurry:
            slurry = CMPSlurry(name=row["slurry_name"], slurry_type=SlurryType.OXIDE)
            session.add(slurry)
            stats["slurries_created"] += 1

        pad = session.query(CMPPad).filter_by(name=row["pad_name"]).first()
        if not pad:
            pad = CMPPad(name=row["pad_name"], pad_type=PadType.HARD)
            session.add(pad)
            stats["pads_created"] += 1

        conditioner = session.query(CMPConditioner).filter_by(name=row["conditioner_name"]).first()
        if not conditioner:
            conditioner = CMPConditioner(name=row["conditioner_name"], disk_type="CVD diamond")
            session.add(conditioner)
            stats["conditioners_created"] += 1

        session.flush()

        # Get or create recipe
        recipe = (
            session.query(CMPRecipe)
            .filter_by(
                tool_id=tool.id, platen_id=platen.id, head_id=head.id, name=row["recipe_name"]
            )
            .first()
        )

        if not recipe:
            recipe = CMPRecipe(
                tool_id=tool.id,
                platen_id=platen.id,
                head_id=head.id,
                name=row["recipe_name"],
                layer_type=LayerType(row["layer_type"]),
                total_polish_time_s=float(row["total_polish_time_s"]),
            )
            session.add(recipe)
            session.flush()

            # Add zone parameters
            zone_params = json.loads(row["zone_params_json"])
            zones = session.query(CMPHeadZone).filter_by(head_id=head.id).all()
            for zone_data in zone_params:
                zone = zones[zone_data["zone_index"]]
                zone_param = CMPRecipeZoneParam(
                    recipe_id=recipe.id,
                    zone_id=zone.id,
                    pressure_psi=zone_data["pressure_psi"],
                    platen_speed_rpm=zone_data["platen_speed_rpm"],
                    head_speed_rpm=zone_data["head_speed_rpm"],
                    slurry_flow_sccm=zone_data["slurry_flow_sccm"],
                )
                session.add(zone_param)
            stats["recipes_created"] += 1

        session.flush()

        # Create run
        run = CMPRun(
            tool_id=tool.id,
            platen_id=platen.id,
            head_id=head.id,
            recipe_id=recipe.id,
            lot_id=row["lot_id"],
            product_name=row.get("product_name"),
            device_layer=row.get("device_layer"),
            wafer_count=int(row["wafer_count"]),
            start_time=pd.to_datetime(row["start_time"]),
            end_time=pd.to_datetime(row["end_time"]),
            operator_id=row.get("operator_id"),
            status=RunStatus(row["status"]),
            notes=row.get("notes"),
            pad_id=pad.id,
            slurry_id=slurry.id,
            conditioner_id=conditioner.id,
        )
        session.add(run)
        stats["runs_created"] += 1

    session.commit()
    logger.info(f"Ingested {stats['runs_created']} runs from {path}")
    return stats


# ============================================================================
# Metrology Ingestion
# ============================================================================


def ingest_cmp_metrology_pre_from_csv(path: str, session: Session) -> Dict[str, Any]:
    """Ingest pre-CMP metrology data"""
    return _ingest_metrology_from_csv(path, session, pre_cmp=True)


def ingest_cmp_metrology_post_from_csv(path: str, session: Session) -> Dict[str, Any]:
    """Ingest post-CMP metrology data"""
    return _ingest_metrology_from_csv(path, session, pre_cmp=False)


def _ingest_metrology_from_csv(path: str, session: Session, pre_cmp: bool) -> Dict[str, Any]:
    """Internal helper for metrology ingestion"""
    df = pd.read_csv(path)

    stats = {
        "runs_matched": 0,
        "wafers_created": 0,
        "site_measurements_created": 0,
        "total_processed": len(df),
    }

    # Group by run
    for (
        tool_name,
        platen_name,
        head_name,
        recipe_name,
        lot_id,
        run_start_time,
    ), group in df.groupby(
        ["tool_name", "platen_name", "head_name", "recipe_name", "lot_id", "run_start_time"]
    ):
        # Find matching run
        tool = session.query(CMPTool).filter_by(name=tool_name).first()
        if not tool:
            continue

        platen = session.query(CMPPlaten).filter_by(tool_id=tool.id, name=platen_name).first()
        if not platen:
            continue

        run = (
            session.query(CMPRun)
            .filter_by(
                tool_id=tool.id,
                platen_id=platen.id,
                lot_id=lot_id,
                start_time=pd.to_datetime(run_start_time),
            )
            .first()
        )

        if not run:
            logger.warning(f"No run found for lot {lot_id} at {run_start_time}")
            continue

        stats["runs_matched"] += 1

        # Group by wafer
        for wafer_id, wafer_group in group.groupby("wafer_id"):
            # Get or create wafer
            wafer = session.query(CMPRunWafer).filter_by(run_id=run.id, wafer_id=wafer_id).first()
            if not wafer:
                wafer = CMPRunWafer(
                    run_id=run.id,
                    wafer_id=wafer_id,
                    slot_number=int(wafer_group.iloc[0]["slot_number"]),
                )
                session.add(wafer)
                session.flush()
                stats["wafers_created"] += 1

            # Add site measurements
            for _, site_row in wafer_group.iterrows():
                site = CMPRunSiteMeasurement(
                    run_wafer_id=wafer.id,
                    site_id=site_row["site_id"],
                    radius_mm=float(site_row["radius_mm"]),
                    theta_deg=float(site_row["theta_deg"]),
                    measurement_time=pd.to_datetime(site_row["measurement_time"]),
                )

                if pre_cmp:
                    site.pre_thickness_nm = float(site_row["thickness_nm"])
                else:
                    site.post_thickness_nm = float(site_row["thickness_nm"])
                    if "local_dishing_nm" in site_row:
                        site.local_dishing_nm = float(site_row["local_dishing_nm"])
                    if "local_erosion_nm" in site_row:
                        site.local_erosion_nm = float(site_row["local_erosion_nm"])

                # Check if site already exists
                existing = (
                    session.query(CMPRunSiteMeasurement)
                    .filter_by(run_wafer_id=wafer.id, site_id=site_row["site_id"])
                    .first()
                )

                if existing:
                    if pre_cmp:
                        existing.pre_thickness_nm = site.pre_thickness_nm
                    else:
                        existing.post_thickness_nm = site.post_thickness_nm
                        existing.local_dishing_nm = site.local_dishing_nm
                        existing.local_erosion_nm = site.local_erosion_nm
                else:
                    session.add(site)
                    stats["site_measurements_created"] += 1

            # Compute removal if both pre and post exist
            if not pre_cmp:
                sites = session.query(CMPRunSiteMeasurement).filter_by(run_wafer_id=wafer.id).all()
                for site in sites:
                    if site.pre_thickness_nm and site.post_thickness_nm:
                        site.removal_nm = site.pre_thickness_nm - site.post_thickness_nm

    session.commit()
    logger.info(f"Ingested metrology for {stats['runs_matched']} runs from {path}")
    return stats


# ============================================================================
# Consumables Ingestion
# ============================================================================


def ingest_cmp_consumables_from_csv(path: str, session: Session) -> Dict[str, Any]:
    """Ingest consumables data"""
    df = pd.read_csv(path)

    stats = {
        "slurries_created": 0,
        "pads_created": 0,
        "conditioners_created": 0,
        "total_processed": len(df),
    }

    for idx, row in df.iterrows():
        cons_type = row["consumable_type"]

        if cons_type == "slurry":
            existing = session.query(CMPSlurry).filter_by(name=row["name"]).first()
            if not existing:
                slurry = CMPSlurry(
                    name=row["name"],
                    vendor=row["vendor"],
                    product_name=row.get("product_name"),
                    slurry_type=SlurryType(row["type_detail"]),
                    lot_id=row.get("lot_id"),
                    pH=float(row["pH"]) if pd.notna(row.get("pH")) else None,
                    nominal_flow_sccm=(
                        float(row["nominal_flow_sccm"])
                        if pd.notna(row.get("nominal_flow_sccm"))
                        else None
                    ),
                )
                session.add(slurry)
                stats["slurries_created"] += 1

        elif cons_type == "pad":
            existing = session.query(CMPPad).filter_by(name=row["name"]).first()
            if not existing:
                pad = CMPPad(
                    name=row["name"],
                    vendor=row["vendor"],
                    product_name=row.get("product_name"),
                    pad_type=PadType(row["type_detail"]),
                    groove_pattern=row.get("groove_pattern"),
                    hardness_shore_d=(
                        float(row["hardness_shore_d"])
                        if pd.notna(row.get("hardness_shore_d"))
                        else None
                    ),
                    thickness_mm=(
                        float(row["thickness_mm"]) if pd.notna(row.get("thickness_mm")) else None
                    ),
                    total_wafer_count=(
                        int(row["total_wafer_count"])
                        if pd.notna(row.get("total_wafer_count"))
                        else 0
                    ),
                )
                session.add(pad)
                stats["pads_created"] += 1

        elif cons_type == "conditioner":
            existing = session.query(CMPConditioner).filter_by(name=row["name"]).first()
            if not existing:
                cond = CMPConditioner(
                    name=row["name"],
                    vendor=row["vendor"],
                    disk_type=row.get("disk_type"),
                    grit_size=row.get("grit_size"),
                )
                session.add(cond)
                stats["conditioners_created"] += 1

    session.commit()
    logger.info(f"Ingested consumables from {path}")
    return stats


# ============================================================================
# FDC Trace Ingestion
# ============================================================================


def ingest_cmp_fdc_traces_from_csv(path: str, session: Session) -> Dict[str, Any]:
    """Ingest FDC trace data"""
    df = pd.read_csv(path)

    stats = {"fdc_traces_created": 0, "total_processed": len(df)}

    for idx, row in df.iterrows():
        # Find matching run
        tool = session.query(CMPTool).filter_by(name=row["tool_name"]).first()
        if not tool:
            continue

        platen = (
            session.query(CMPPlaten).filter_by(tool_id=tool.id, name=row["platen_name"]).first()
        )
        if not platen:
            continue

        run = (
            session.query(CMPRun)
            .filter_by(
                tool_id=tool.id,
                platen_id=platen.id,
                lot_id=row["lot_id"],
                start_time=pd.to_datetime(row["run_start_time"]),
            )
            .first()
        )

        if not run:
            logger.warning(f"No run found for lot {row['lot_id']}")
            continue

        # Parse data values
        data_str = row["data_values"]
        data_values = [float(x) for x in data_str.split(",")]

        # Create FDC trace
        trace = CMPFdcTrace(
            run_id=run.id,
            wafer_id=row.get("wafer_id"),
            signal_type=FdcSignalType(row["signal_type"]),
            sample_rate_hz=float(row["sample_rate_hz"]),
            duration_s=float(row["duration_s"]),
            data_json=data_values,
            mean_value=sum(data_values) / len(data_values),
            std_value=pd.Series(data_values).std(),
            min_value=min(data_values),
            max_value=max(data_values),
        )
        session.add(trace)
        stats["fdc_traces_created"] += 1

    session.commit()
    logger.info(f"Ingested {stats['fdc_traces_created']} FDC traces from {path}")
    return stats

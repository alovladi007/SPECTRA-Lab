"""Synchronous CVD run export (Phase 6.4).

Builds a CSV (telemetry time-series) or PDF (full run report via
CVDRunReportGenerator) for one run. This is the engine behind
GET /api/v1/cvd/runs/{run_id}/export — the Export buttons' backend.

The old Celery task export path was orphaned (no route ever invoked it)
and referenced attribute names that no longer exist on the models
(CVDTelemetry.run_id/.timestamp/.temperatures, CVDRun.started_at) — it
would have crashed on first use. This module queries the REAL columns
(cvd_run_id, ts, temperature_zones_c, gas_flows_sccm, start_time/end_time)
and the task now delegates here.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from ..models.cvd import CVDRecipe, CVDResult, CVDRun, CVDTelemetry


def export_cvd_run(db: Session, run_id: UUID, fmt: str) -> Tuple[Path, str, str]:
    """Return (file_path, media_type, filename) for the requested export.

    Raises LookupError when the run doesn't exist (callers map to 404) and
    ValueError for an unsupported format or a CSV request with no telemetry
    (callers map to 400).
    """
    run: Optional[CVDRun] = db.query(CVDRun).filter(CVDRun.id == run_id).first()
    if run is None:
        raise LookupError(f"Run {run_id} not found")

    telemetry = (
        db.query(CVDTelemetry)
        .filter(CVDTelemetry.cvd_run_id == run_id)
        .order_by(CVDTelemetry.ts.asc())
        .all()
    )

    fmt = fmt.lower()
    if fmt == "csv":
        if not telemetry:
            raise ValueError("Run has no telemetry to export")
        return _telemetry_csv(run, telemetry)
    if fmt == "pdf":
        return _run_pdf(db, run, telemetry)
    raise ValueError(f"Unsupported export format '{fmt}' (csv | pdf)")


def _telemetry_csv(run: CVDRun, telemetry) -> Tuple[Path, str, str]:
    # Flatten the JSONB zone/gas maps into stable columns: union of keys in
    # first-seen order, so every row lines up.
    zone_keys: list[str] = []
    gas_keys: list[str] = []
    for t in telemetry:
        for k in t.temperature_zones_c or {}:
            if k not in zone_keys:
                zone_keys.append(k)
        for k in t.gas_flows_sccm or {}:
            if k not in gas_keys:
                gas_keys.append(k)

    header = (
        ["ts", "chamber_pressure_torr", "rf_power_w", "rf_reflected_w", "dc_bias_v"]
        + [f"temp_{k}_c" for k in zone_keys]
        + [f"flow_{k}_sccm" for k in gas_keys]
    )

    out = Path(tempfile.mkdtemp(prefix="cvd_export_")) / f"cvd_run_{run.run_number}_telemetry.csv"
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for t in telemetry:
            zones = t.temperature_zones_c or {}
            gases = t.gas_flows_sccm or {}
            writer.writerow(
                [
                    t.ts.isoformat() if t.ts else "",
                    t.chamber_pressure_torr,
                    t.rf_power_w,
                    t.rf_reflected_w,
                    t.dc_bias_v,
                ]
                + [zones.get(k) for k in zone_keys]
                + [gases.get(k) for k in gas_keys]
            )
    return out, "text/csv", out.name


def _run_pdf(db: Session, run: CVDRun, telemetry) -> Tuple[Path, str, str]:
    from .pdf_generator import CVDRunReportGenerator

    recipe: Optional[CVDRecipe] = (
        db.query(CVDRecipe).filter(CVDRecipe.id == run.cvd_recipe_id).first()
        if run.cvd_recipe_id
        else None
    )
    results = db.query(CVDResult).filter(CVDResult.cvd_run_id == run.id).all()

    run_data = {
        "id": str(run.id),
        "run_number": run.run_number,
        "recipe_id": str(run.cvd_recipe_id) if run.cvd_recipe_id else None,
        "org_id": str(run.org_id),
        "status": run.status.value if hasattr(run.status, "value") else str(run.status),
        "started_at": run.start_time.isoformat() if run.start_time else None,
        "finished_at": run.end_time.isoformat() if run.end_time else None,
        "recipe": {
            "name": recipe.name if recipe else None,
            "gas_flows_sccm": (recipe.gas_flows if recipe else {}) or {},
        },
    }
    telemetry_data = [
        {
            "timestamp": t.ts.isoformat() if t.ts else None,
            "temperatures": t.temperature_zones_c or {},
            "pressures": (
                {"chamber": t.chamber_pressure_torr} if t.chamber_pressure_torr is not None else {}
            ),
            "gas_flows": t.gas_flows_sccm or {},
        }
        for t in telemetry
    ]
    results_data = None
    if results:
        r = results[0]
        results_data = {
            "thickness_mean_nm": r.thickness_mean_nm,
            "thickness_uniformity_pct": r.thickness_uniformity_pct,
            "film_material": r.film_material,
        }

    out_dir = Path(tempfile.mkdtemp(prefix="cvd_export_"))
    generator = CVDRunReportGenerator(output_dir=str(out_dir))
    pdf_path = generator.generate_report(
        run_data,
        telemetry_data,
        results_data=results_data,
        output_filename=f"cvd_run_{run.run_number}_report.pdf",
    )
    return Path(pdf_path), "application/pdf", Path(pdf_path).name

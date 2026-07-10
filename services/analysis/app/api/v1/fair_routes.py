"""FAIR data-export endpoint — generate a real FAIR package (JSON-LD + RO-Crate +
DataCite XML + checksum) from dataset metadata, using the existing
app/export/fair_export.py engine.

Authenticated compute endpoint: the caller posts dataset descriptors, we return
the FAIR-compliant package. Backs the LIMS FAIR Export page, which previously
fabricated DOIs and a mock export list.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.export.fair_export import FAIRDataPackage
from services.shared.db.deps import get_current_user

logger = logging.getLogger(__name__)

# Auth-gated router-wide (no health route lives here, so nothing needs to
# stay public — same pattern as the PVD/CMP analytics routers).
router = APIRouter(
    prefix="/api/v1/fair",
    tags=["FAIR Export"],
    dependencies=[Depends(get_current_user)],
)


class FAIRExportRequest(BaseModel):
    title: str = Field(..., description="Dataset title")
    description: str = Field(..., description="Dataset description / abstract")
    creators: List[str] = Field(..., description="Creator / author names")
    organization: str = Field("SPECTRA-Lab", description="Publishing organization")
    process_type: str = Field("characterization", description="Process/method type")
    wafer_id: Optional[str] = None
    lot_id: Optional[str] = None
    recipe_id: Optional[str] = None
    equipment_id: Optional[str] = None


@router.post("/export", summary="Generate a FAIR data package (JSON-LD/RO-Crate/DataCite)")
def fair_export(req: FAIRExportRequest) -> Dict[str, Any]:
    """Build a FAIR-compliant package from the supplied dataset metadata and
    return its JSON-LD, RO-Crate, DataCite XML, and SHA-256 checksum."""
    if not req.creators:
        raise HTTPException(status_code=400, detail="at least one creator is required")
    try:
        dataset_id = str(uuid.uuid4())
        pkg = FAIRDataPackage(
            dataset_id=dataset_id,
            title=req.title,
            description=req.description,
            creators=req.creators,
            organization=req.organization,
        )
        pkg.set_metadata(
            process_type=req.process_type,
            wafer_id=req.wafer_id,
            lot_id=req.lot_id,
            recipe_id=req.recipe_id,
            equipment_id=req.equipment_id,
        )
        return {
            "dataset_id": dataset_id,
            "title": req.title,
            "json_ld": pkg.export_json_ld(),
            "ro_crate": pkg.export_ro_crate(),
            "datacite_xml": pkg.export_datacite_xml(),
            "checksum_sha256": pkg.calculate_checksum(),
            "license": "CC-BY-4.0",
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"FAIR export failed: {exc}") from exc
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("FAIR export failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

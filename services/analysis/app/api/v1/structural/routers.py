"""Structural-analysis endpoints — real XRD crystallography.

Backed by app/methods/structural/xrd_service.py (which wraps the existing
XRDAnalyzer: scipy peak detection, Bragg's law d-spacing, Scherrer crystallite
size). Replaces the frontend's mock diffraction patterns. Compute endpoints;
400 on bad input. All analyze routes require an authenticated user (no role
guard); only the health probe stays public on a separate router.
"""

from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from services.shared.db.deps import get_current_user

from app.methods.structural.xrd_service import CU_KALPHA_ANGSTROM, analyze_xrd
from app.methods.structural.profilometry import analyze_roughness

logger = logging.getLogger(__name__)

# Router-level auth gate (same pattern as app/modules/cmp/routers.py): every
# current and future analyze route requires a logged-in user by default.
router = APIRouter(
    prefix="/api/v1/structural",
    tags=["Structural Analysis"],
    dependencies=[Depends(get_current_user)],
)

# Deliberately UN-gated router for the health probe only. Registered
# separately in app/main.py.
health_router = APIRouter(prefix="/api/v1/structural", tags=["Structural Analysis"])


class XRDRequest(BaseModel):
    two_theta: List[float] = Field(..., description="2θ angles (degrees)")
    intensity: List[float] = Field(..., description="Measured intensity (counts)")
    wavelength_angstrom: float = Field(
        CU_KALPHA_ANGSTROM, description="X-ray wavelength (Å); default Cu Kα1"
    )
    prominence: float = Field(0.05, description="Peak prominence on the normalised pattern")


@router.post("/xrd/analyze", summary="Analyze an XRD pattern (peaks, d-spacing, crystallite size)")
async def xrd_analyze(req: XRDRequest):
    try:
        return analyze_xrd(
            req.two_theta,
            req.intensity,
            wavelength_angstrom=req.wavelength_angstrom,
            prominence=req.prominence,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # pragma: no cover - defensive
        logger.error("XRD analysis failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class RoughnessRequest(BaseModel):
    profile: List[float] = Field(
        ..., description="Height/intensity profile samples along a line (nm/µm/a.u.)"
    )


@router.post("/roughness/analyze", summary="Surface roughness (Ra/Rq/Rz) from a profile")
async def roughness_analyze(request: RoughnessRequest):
    """ISO-4287 amplitude roughness parameters from a 1-D microscopy/AFM/stylus
    height profile."""
    try:
        return analyze_roughness(request.profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Roughness analysis failed: {exc}")


@health_router.get("/health", summary="Structural analysis module health")
async def health():
    return {
        "status": "healthy",
        "service": "structural-analysis",
        "methods": ["xrd", "roughness"],
    }

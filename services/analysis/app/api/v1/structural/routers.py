"""Structural-analysis endpoints — real XRD crystallography.

Backed by app/methods/structural/xrd_service.py (which wraps the existing
XRDAnalyzer: scipy peak detection, Bragg's law d-spacing, Scherrer crystallite
size). Replaces the frontend's mock diffraction patterns. Unauthenticated
compute endpoint; 400 on bad input.
"""

from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.methods.structural.xrd_service import CU_KALPHA_ANGSTROM, analyze_xrd

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/structural", tags=["Structural Analysis"])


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


@router.get("/health", summary="Structural analysis module health")
async def health():
    return {"status": "healthy", "service": "structural-analysis", "methods": ["xrd"]}

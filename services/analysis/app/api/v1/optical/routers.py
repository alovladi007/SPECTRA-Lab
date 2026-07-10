"""Optical-spectroscopy endpoints — real DSP over UV-Vis-NIR / FTIR / Raman.

Backed by app/methods/optical/spectroscopy.py (Beer-Lambert, scipy peak
detection, Tauc band-gap). Replaces the frontend's locally-generated mock
spectra. Compute endpoints: the caller passes a spectrum, we return the
analysis. All analyze routes require an authenticated user (no role guard);
only the health probe stays public on a separate router.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from services.shared.db.deps import get_current_user

from app.methods.optical.spectroscopy import analyze_peak_spectrum, analyze_pl, analyze_uv_vis
from app.methods.optical.ellipsometry import analyze_ellipsometry

logger = logging.getLogger(__name__)

# Router-level auth gate (same pattern as app/modules/cmp/routers.py): every
# current and future analyze route requires a logged-in user by default.
router = APIRouter(
    prefix="/api/v1/optical",
    tags=["Optical Spectroscopy"],
    dependencies=[Depends(get_current_user)],
)

# Deliberately UN-gated router for the health probe only. Registered
# separately in app/main.py.
health_router = APIRouter(prefix="/api/v1/optical", tags=["Optical Spectroscopy"])


class UVVisRequest(BaseModel):
    wavelength_nm: List[float] = Field(..., description="Wavelength axis (nm)")
    signal: List[float] = Field(..., description="Measured signal")
    signal_type: str = Field(
        "transmittance", description="transmittance | absorbance | reflectance"
    )
    compute_band_gap: bool = Field(True, description="Estimate the optical band gap via Tauc plot")
    transition: str = Field("direct", description="direct | indirect (Tauc exponent)")


class PeakSpectrumRequest(BaseModel):
    x: List[float] = Field(..., description="Wavenumber (FTIR) or Raman shift, cm^-1")
    intensity: List[float] = Field(..., description="Measured intensity / absorbance")


def _bad_request(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@router.post("/uv-vis/analyze", summary="Analyze a UV-Vis-NIR spectrum")
async def uv_vis_analyze(req: UVVisRequest):
    try:
        return analyze_uv_vis(
            req.wavelength_nm,
            req.signal,
            signal_type=req.signal_type,
            compute_band_gap=req.compute_band_gap,
            transition=req.transition,
        )
    except ValueError as e:
        raise _bad_request(e)
    except Exception as e:  # pragma: no cover - defensive
        logger.error("UV-Vis analysis failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ftir/analyze", summary="Analyze an FTIR spectrum")
async def ftir_analyze(req: PeakSpectrumRequest):
    try:
        return analyze_peak_spectrum(req.x, req.intensity, kind="ftir", x_label="wavenumber_cm-1")
    except ValueError as e:
        raise _bad_request(e)
    except Exception as e:  # pragma: no cover - defensive
        logger.error("FTIR analysis failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/raman/analyze", summary="Analyze a Raman spectrum")
async def raman_analyze(req: PeakSpectrumRequest):
    try:
        return analyze_peak_spectrum(req.x, req.intensity, kind="raman", x_label="raman_shift_cm-1")
    except ValueError as e:
        raise _bad_request(e)
    except Exception as e:  # pragma: no cover - defensive
        logger.error("Raman analysis failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class PLRequest(BaseModel):
    wavelength_nm: List[float] = Field(..., description="Emission wavelength axis (nm)")
    intensity: List[float] = Field(..., description="PL emission intensity")


@router.post("/pl/analyze", summary="Analyze a photoluminescence spectrum")
async def pl_analyze(req: PLRequest):
    """Emission peaks + per-peak energy (E=hc/λ); dominant peak ≈ emission/band-gap energy."""
    try:
        return analyze_pl(req.wavelength_nm, req.intensity)
    except ValueError as e:
        raise _bad_request(e)
    except Exception as e:  # pragma: no cover - defensive
        logger.error("PL analysis failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class EllipsometryRequest(BaseModel):
    psi_deg: List[float] = Field(..., description="Ellipsometric angle Ψ (degrees)")
    delta_deg: List[float] = Field(..., description="Ellipsometric angle Δ (degrees)")
    angle_of_incidence_deg: float = Field(..., description="Angle of incidence (degrees)")
    wavelength_nm: Optional[List[float]] = Field(None, description="Wavelength axis (nm), optional")


@router.post("/ellipsometry/analyze", summary="Pseudo-dielectric function from Ψ/Δ")
async def ellipsometry_analyze(req: EllipsometryRequest):
    """Pseudo-dielectric function ⟨ε⟩ and pseudo n,k from the ellipsometric
    angles via the exact two-phase (bulk) inversion."""
    try:
        return analyze_ellipsometry(
            req.psi_deg,
            req.delta_deg,
            req.angle_of_incidence_deg,
            wavelength_nm=req.wavelength_nm,
        )
    except ValueError as e:
        raise _bad_request(e)
    except Exception as e:  # pragma: no cover - defensive
        logger.error("Ellipsometry analysis failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@health_router.get("/health", summary="Optical spectroscopy module health")
async def health():
    return {
        "status": "healthy",
        "service": "optical-spectroscopy",
        "methods": ["uv-vis", "ftir", "raman", "pl", "ellipsometry"],
    }

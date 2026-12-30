"""
Simulation API Routers

FastAPI endpoints for diffusion and oxidation simulations.
This file will be populated with the actual routers.py from the Diffusion Module Skeleton Package.

Expected endpoints:
- POST /simulation/diffusion - Run diffusion simulation
- POST /simulation/oxidation - Run oxidation simulation
- POST /simulation/calibrate - Calibrate model parameters
- GET /simulation/jobs/{job_id} - Get job status
- GET /simulation/results/{simulation_id} - Get simulation results
"""

from fastapi import APIRouter, Depends, HTTPException
from typing import Dict, List, Optional
import uuid
import logging
from datetime import datetime
import numpy as np

from services.shared.db.deps import get_current_user

from .schemas import (
    DiffusionRequest,
    DiffusionResponse,
    DiffusionProfile,
    OxidationRequest,
    OxidationResponse,
    CalibrationDataPoint,
    CalibrationRequest,
    CalibrationResponse,
    SimulationJob,
)

# Import diffusion simulation functions
from app.simulation.diffusion import (
    constant_source_profile,
    junction_depth as calc_junction_depth,
    sheet_resistance_estimate,
)

# Import the real Deal-Grove thermal-oxidation model.
from app.simulation.oxidation import get_rate_constants, thickness_at_time

# Import database functions (with graceful fallback)
try:
    from app.simulation.database import (
        save_simulation,
        get_simulation,
        health_check as db_health_check,
    )

    DATABASE_AVAILABLE = True
    logger = logging.getLogger(__name__)
    logger.info("Database integration enabled")
except Exception as e:
    DATABASE_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning(f"Database not available, using in-memory storage: {e}")

# All simulation endpoints require an authenticated user (same pattern as
# app/modules/cmp/routers.py). Compute-only surface: any authenticated user
# may run them — no role guard. Mounted under /api/v1 in app/main.py.
router = APIRouter(
    prefix="/simulation",
    tags=["Simulation"],
    dependencies=[Depends(get_current_user)],
)

# Deliberately UN-gated router for the health probe only. Registered
# separately in app/main.py (same /api/v1 mount prefix).
health_router = APIRouter(prefix="/simulation", tags=["Simulation"])

# In-memory storage (fallback when database unavailable)
jobs_db: Dict[str, Dict] = {}
results_db: Dict[str, Dict] = {}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def save_simulation_result(
    simulation_id: str,
    simulation_type: str,
    parameters: dict,
    results: dict,
    execution_time_ms: int = None,
    organization_id: str = None,
    user: object = None,
):
    """
    Save simulation result to database (if available) or in-memory storage

    Args:
        simulation_id: Unique simulation identifier
        simulation_type: Type of simulation (diffusion, oxidation, etc.)
        parameters: Input parameters
        results: Simulation results
        execution_time_ms: Execution time in milliseconds
    """
    if DATABASE_AVAILABLE:
        try:
            save_simulation(
                {
                    "simulation_id": simulation_id,
                    "simulation_type": simulation_type,
                    "parameters": parameters,
                    "results": results,
                    "status": "completed",
                    "execution_time_ms": execution_time_ms,
                    "module_version": "1.12.0",
                    "created_at": datetime.utcnow(),
                    "organization_id": organization_id,
                    "user_id": str(getattr(user, "id", "")) or None,
                    "user_email": getattr(user, "email", None),
                }
            )
            logger.debug(f"Simulation {simulation_id} saved to database")
        except Exception as e:
            logger.warning(f"Failed to save to database, using memory: {e}")
            results_db[simulation_id] = {**results, "parameters": parameters}
    else:
        results_db[simulation_id] = {**results, "parameters": parameters}


def get_simulation_result(simulation_id: str) -> Optional[dict]:
    """Get simulation result from database or in-memory storage"""
    if DATABASE_AVAILABLE:
        try:
            result = get_simulation(simulation_id)
            if result:
                return result
        except Exception as e:
            logger.warning(f"Failed to get from database, checking memory: {e}")

    return results_db.get(simulation_id)


# ============================================================================
# DIFFUSION SIMULATION ENDPOINTS
# ============================================================================


@router.post("/diffusion", response_model=DiffusionResponse)
async def run_diffusion_simulation(
    request: DiffusionRequest, current_user=Depends(get_current_user)
):
    """
    Run a diffusion simulation using ERFC analytical solutions

    Supports:
    - Constant source diffusion (surface concentration held constant)
    - Limited source diffusion (Gaussian from fixed dose)
    - Common dopants: boron, phosphorus, arsenic

    Uses Session 2 implementation - Production ready!
    """
    import time

    try:
        # Generate unique ID and start timer
        simulation_id = str(uuid.uuid4())
        start_time = time.time()

        # Use quick helper function for constant-source diffusion (default)
        if request.model in ["fick", "erfc"]:
            # The API uses micrometres. The numerical kernels take nm.
            x = np.linspace(0, request.depth * 1000.0, request.grid_points)

            # Convert time from minutes to seconds
            time_seconds = request.time * 60

            # Get dopant parameters
            dopant_params = {
                "boron": (0.76, 3.46),
                "phosphorus": (3.85, 3.66),
                "arsenic": (0.066, 3.44),
            }

            D0, Ea = dopant_params.get(request.dopant, (0.76, 3.46))

            # Run simulation
            C = constant_source_profile(
                x=x,
                t=time_seconds,
                T=request.temperature,
                D0=D0,
                Ea=Ea,
                Cs=request.initial_concentration,
                NA0=1e15,  # Background doping
            )

            # Compare introduced dopant with the opposing background. The
            # total profile approaches that background only asymptotically.
            try:
                xj = calc_junction_depth(C - 1e15, x, 1e15, method="linear")
            except ValueError:
                xj = None

            # Calculate sheet resistance (assume n-type for P, As; p-type for B)
            dopant_type = "p" if request.dopant == "boron" else "n"
            Rs = sheet_resistance_estimate(C, x, dopant_type=dopant_type)

            # Build response
            response = DiffusionResponse(
                simulation_id=simulation_id,
                status="completed",
                profile=DiffusionProfile(depth=(x / 1000).tolist(), concentration=C.tolist()),
                junction_depth=float(xj / 1000) if xj is not None else None,
                sheet_resistance=float(Rs),
                metadata={
                    "model": "erfc (constant source)",
                    "temperature": request.temperature,
                    "time": request.time,
                    "dopant": request.dopant,
                    "D0": D0,
                    "Ea": Ea,
                    "depth_unit": "µm",
                    "background_cm3": 1e15,
                },
            )
        else:
            raise ValueError(f"Model '{request.model}' not yet implemented. Use 'fick' or 'erfc'.")

        # Store result (database or in-memory)
        execution_time_ms = int((time.time() - start_time) * 1000)
        save_simulation_result(
            simulation_id=simulation_id,
            simulation_type="diffusion",
            parameters=request.dict(),
            results=response.dict(),
            execution_time_ms=execution_time_ms,
            organization_id=str(getattr(current_user, "organization_id", "")) or None,
            user=current_user,
        )

        logger.info(
            f"Diffusion simulation {simulation_id} completed in {execution_time_ms}ms using {request.model} model"
        )
        return response

    except Exception as e:
        logger.error(f"Diffusion simulation failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/diffusion/{simulation_id}", response_model=DiffusionResponse)
async def get_diffusion_result(simulation_id: str):
    """Get diffusion simulation result by ID"""
    result = get_simulation_result(simulation_id)
    if not result:
        raise HTTPException(status_code=404, detail="Simulation not found")

    return result


# ============================================================================
# OXIDATION SIMULATION ENDPOINTS
# ============================================================================


@router.post("/oxidation", response_model=OxidationResponse)
async def run_oxidation_simulation(
    request: OxidationRequest, current_user=Depends(get_current_user)
):
    """Run a thermal-oxidation simulation using the real Deal-Grove model.

    Solves x_ox² + A·x_ox = B·(t + τ) via app.simulation.oxidation.deal_grove,
    with temperature-dependent Arrhenius rate constants — not the previous
    hardcoded linear ramp. The model works in hours/μm; the API contract is
    minutes/nm, so units are converted at the boundary.
    """
    import time

    try:
        simulation_id = str(uuid.uuid4())
        start_time = time.time()

        t_min = request.time
        x_i_um = request.initial_oxide_thickness / 1000.0  # nm → μm

        time_points_min = np.linspace(0.0, t_min, 101)
        thickness_um = np.asarray(
            thickness_at_time(
                time_points_min / 60.0,  # minutes → hours
                request.temperature,
                request.ambient,
                request.pressure,
                x_i=x_i_um,
            ),
            dtype=float,
        )
        thickness_nm = thickness_um * 1000.0  # μm → nm

        B, B_over_A = get_rate_constants(request.temperature, request.ambient, request.pressure)

        final_thickness = float(thickness_nm[-1])
        growth_rate = (
            (final_thickness - request.initial_oxide_thickness) / t_min if t_min > 0 else 0.0
        )

        response = OxidationResponse(
            simulation_id=simulation_id,
            status="completed",
            final_thickness=final_thickness,
            growth_rate=growth_rate,
            time_points=time_points_min.tolist(),
            thickness_profile=thickness_nm.tolist(),
            deal_grove_params={
                "B_um2_per_hr": float(B),
                "B_over_A_um_per_hr": float(B_over_A),
                "A_um": float(B / B_over_A) if B_over_A else 0.0,
            },
        )

        execution_time_ms = int((time.time() - start_time) * 1000)
        save_simulation_result(
            simulation_id=simulation_id,
            simulation_type="oxidation",
            parameters=request.dict(),
            results=response.dict(),
            execution_time_ms=execution_time_ms,
            organization_id=str(getattr(current_user, "organization_id", "")) or None,
            user=current_user,
        )

        logger.info(f"Oxidation simulation {simulation_id} completed in {execution_time_ms}ms")
        return response

    except ValueError as e:
        # e.g. invalid ambient ("dry"/"wet" only) from get_rate_constants
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Oxidation simulation failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/oxidation/{simulation_id}", response_model=OxidationResponse)
async def get_oxidation_result(simulation_id: str):
    """Get oxidation simulation result by ID"""
    result = get_simulation_result(simulation_id)
    if not result:
        raise HTTPException(status_code=404, detail="Simulation not found")

    return result


# ============================================================================
# MODEL CALIBRATION ENDPOINTS
# ============================================================================


def _predict_for_calibration(model_type: str, dp: CalibrationDataPoint) -> float:
    """Model prediction for one calibration point, in physical units.

    oxidation → oxide thickness (nm) from the Deal-Grove model.
    diffusion → junction depth from the erfc constant-source profile vs the
                background doping.

    `process_params` carries the per-point conditions (ambient/pressure for
    oxidation; dopant/surface_conc/background for diffusion) with sensible
    defaults so a minimal {temperature, time, measured_value} point still
    works.
    """
    params = dp.process_params or {}
    if model_type == "oxidation":
        ambient = str(params.get("ambient", "dry"))
        pressure = float(params.get("pressure", 1.0))
        th_um = float(thickness_at_time(dp.time / 60.0, dp.temperature, ambient, pressure))
        return th_um * 1000.0  # μm → nm
    if model_type == "diffusion":
        dopant = str(params.get("dopant", "boron"))
        Cs = float(params.get("surface_concentration", 1e20))
        N_bg = float(params.get("background_doping", 1e15))
        depth = float(params.get("depth", 2000.0))
        D0, Ea = {
            "boron": (0.76, 3.46),
            "phosphorus": (3.85, 3.66),
            "arsenic": (0.066, 3.44),
        }.get(dopant, (0.76, 3.46))
        x = np.linspace(0.0, depth, 1000)
        C = constant_source_profile(
            x=x, t=dp.time * 60.0, T=dp.temperature, D0=D0, Ea=Ea, Cs=Cs, NA0=N_bg
        )
        try:
            return float(calc_junction_depth(C - N_bg, x, N_bg))
        except ValueError:
            # No junction within the modelled depth — treat as zero so the
            # fit still has a finite point rather than 500ing.
            return 0.0
    raise HTTPException(
        status_code=400,
        detail=f"Unknown model_type '{model_type}'. Use 'oxidation' or 'diffusion'.",
    )


@router.post("/calibrate", response_model=CalibrationResponse)
async def calibrate_model(request: CalibrationRequest):
    """Calibrate a simulation model to measured data via least squares.

    Computes the model's prediction for every calibration point, then fits a
    first-order bias correction `measured ≈ scale·predicted + offset`
    (`np.polyfit` degree 1) and reports the REAL RMSE and R² of that fit. The
    `scale` term absorbs unit/systematic differences; R²/RMSE measure the
    residual fit quality. Unlike the previous implementation — which returned
    a constant `rmse=2.5 / r²=0.98` no matter what — these numbers genuinely
    vary with the supplied data.
    """
    try:
        calibration_id = str(uuid.uuid4())

        if len(request.calibration_data) < 2:
            raise HTTPException(status_code=400, detail="Calibration needs at least 2 data points.")

        predicted = np.array(
            [_predict_for_calibration(request.model_type, dp) for dp in request.calibration_data],
            dtype=float,
        )
        measured = np.array([dp.measured_value for dp in request.calibration_data], dtype=float)

        if np.ptp(predicted) > 0:
            scale, offset = np.polyfit(predicted, measured, 1)
        else:
            # Degenerate predictions (all equal) — fit offset only.
            scale, offset = 1.0, float(np.mean(measured - predicted))

        fitted = scale * predicted + offset
        residuals = measured - fitted
        rmse = float(np.sqrt(np.mean(residuals**2)))
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((measured - measured.mean()) ** 2))
        r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0

        response = CalibrationResponse(
            calibration_id=calibration_id,
            status="completed",
            calibrated_params={"scale": float(scale), "offset": float(offset)},
            rmse=rmse,
            r_squared=r_squared,
        )

        results_db[calibration_id] = response.dict()
        logger.info(
            "Model calibration %s (%s): rmse=%.4g r2=%.4g over %d points",
            calibration_id,
            request.model_type,
            rmse,
            r_squared,
            len(measured),
        )
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Model calibration failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# JOB MANAGEMENT ENDPOINTS
# ============================================================================


@router.get("/jobs/{job_id}", response_model=SimulationJob)
async def get_job_status(job_id: str):
    """Get simulation job status"""
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="Job not found")

    return jobs_db[job_id]


@router.get("/jobs", response_model=List[SimulationJob])
async def list_jobs(limit: int = 50):
    """List all simulation jobs"""
    return list(jobs_db.values())[:limit]


# ============================================================================
# UTILITY ENDPOINTS
# ============================================================================


@health_router.get("/health")
async def health_check():
    """Health check for simulation service"""
    db_status = "disconnected"
    if DATABASE_AVAILABLE:
        try:
            if db_health_check():
                db_status = "connected"
        except:
            db_status = "error"

    return {
        "status": "healthy",
        "service": "simulation",
        "database_status": db_status,
        "storage_mode": (
            "database" if (DATABASE_AVAILABLE and db_status == "connected") else "memory"
        ),
        "simulations_completed": len(results_db),
        "active_jobs": len([j for j in jobs_db.values() if j.get("status") == "running"]),
    }


@router.delete("/clear")
async def clear_all_data():
    """Clear all simulation data (development only)"""
    global jobs_db, results_db
    jobs_db = {}
    results_db = {}
    return {"message": "All simulation data cleared"}


# Export routers
__all__ = ["router", "health_router"]

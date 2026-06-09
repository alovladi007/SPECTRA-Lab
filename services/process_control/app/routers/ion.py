"""Ion Implantation API endpoints.

REST API for:
- Creating and managing ion implantation runs
- Querying run status and results
- Simulating dose profiles
- Accessing SPC and VM data

All endpoints require authentication and RBAC permissions.
"""

from typing import Optional, List
from datetime import datetime
import uuid

from services.shared.tenancy import set_session_tenant

from fastapi import APIRouter, Depends, HTTPException, status, Query
from pydantic import BaseModel, Field

from app.auth import (
    User,
    Permission,
    require_permission,
    require_org_access,
    AuditLogger,
)
from app.models.job import (
    JobStore,
    JobType,
    Job,
)
from app.tasks.ion_tasks import (
    execute_ion_run,
    simulate_dose_profile,
    validate_ion_recipe,
)
from app.celery_safe import best_effort

# ============================================================================
# Router Setup
# ============================================================================

router = APIRouter(
    prefix="/api/ion",
    tags=["ion-implantation"],
)


# ============================================================================
# Request/Response Models
# ============================================================================


class IonRunRequest(BaseModel):
    """Request to create an ion implantation run."""

    # Recipe parameters
    species: str = Field(..., description="Dopant species (B, P, As, BF2, In, Sb)")
    energy_kev: float = Field(..., ge=1, le=200, description="Implant energy (keV)")
    dose_atoms_cm2: float = Field(..., ge=1e11, le=1e16, description="Target dose (atoms/cm²)")
    tilt_deg: float = Field(7.0, ge=0, le=90, description="Tilt angle (degrees)")
    twist_deg: float = Field(0.0, ge=0, le=90, description="Twist angle (degrees)")

    # Beam parameters
    beam_current_ma: float = Field(..., ge=0.1, le=50, description="Beam current (mA)")
    scan_speed_mm_s: float = Field(50.0, ge=1, le=100, description="Scan speed (mm/s)")

    # Wafer parameters
    wafer_diameter_mm: float = Field(300, description="Wafer diameter (mm)")
    wafer_id: Optional[str] = Field(None, description="Wafer identifier")

    # Optional metadata
    lot_id: Optional[str] = Field(None, description="Lot identifier")
    comments: Optional[str] = Field(None, description="Run comments")

    class Config:
        schema_extra = {
            "example": {
                "species": "P",
                "energy_kev": 40.0,
                "dose_atoms_cm2": 1e15,
                "tilt_deg": 7.0,
                "twist_deg": 0.0,
                "beam_current_ma": 5.0,
                "scan_speed_mm_s": 50.0,
                "wafer_diameter_mm": 300,
                "wafer_id": "W12345",
                "lot_id": "LOT-001",
                "comments": "Test run for process development",
            }
        }


class IonRunResponse(BaseModel):
    """Response for ion run creation."""

    run_id: str
    job_id: str
    status: str
    created_at: datetime
    message: str


class IonRunStatus(BaseModel):
    """Full ion run status with results."""

    run_id: str
    job_id: str
    status: str
    progress: float
    current_step: str

    # Recipe
    recipe: dict

    # Timing
    created_at: datetime
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    duration_seconds: Optional[float]

    # Results (if completed)
    final_dose_atoms_cm2: Optional[float] = None
    dose_error_pct: Optional[float] = None
    vm_prediction: Optional[dict] = None
    spc_alerts_count: Optional[int] = None

    # Artifacts
    logs_uri: Optional[str] = None
    artifacts: List[dict] = Field(default_factory=list)

    # Error (if failed)
    error_message: Optional[str] = None


class DoseProfileRequest(BaseModel):
    """Request for dose profile simulation."""

    species: str = Field(..., description="Dopant species")
    energy_kev: float = Field(..., ge=1, le=200, description="Implant energy (keV)")
    dose_atoms_cm2: float = Field(..., ge=1e11, le=1e16, description="Dose (atoms/cm²)")
    tilt_deg: float = Field(7.0, ge=0, le=90, description="Tilt angle")
    twist_deg: float = Field(0.0, ge=0, le=90, description="Twist angle")

    class Config:
        schema_extra = {
            "example": {
                "species": "B",
                "energy_kev": 20.0,
                "dose_atoms_cm2": 5e14,
                "tilt_deg": 7.0,
                "twist_deg": 0.0,
            }
        }


class DoseProfileResponse(BaseModel):
    """Response with 1D and 2D dose profiles."""

    profile_1d: dict
    profile_2d: dict
    metadata: dict


# ============================================================================
# Endpoints
# ============================================================================


@router.post(
    "/runs",
    response_model=IonRunResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create ion implantation run",
    description="""
    Create and enqueue an ion implantation run.

    The run will be validated against SOP and calibration, then enqueued
    as a Celery background job. Returns immediately with job ID for tracking.

    **Required permission**: `ion:create_run`

    **Validation checks**:
    - Species must be supported (B, P, As, BF2, In, Sb)
    - Energy range: 1-200 keV
    - Dose range: 1e11 - 1e16 atoms/cm²
    - Tilt/twist angles: 0-90°
    - Beam current: 0.1-50 mA
    - Scan speed: 1-100 mm/s

    **Process flow**:
    1. Validate recipe
    2. Create job record
    3. Enqueue Celery task
    4. Return job ID for progress tracking
    """,
)
async def create_ion_run(
    request: IonRunRequest,
    user: User = Depends(require_permission(Permission.ION_CREATE_RUN)),
) -> IonRunResponse:
    """Create and enqueue an ion implantation run."""

    # Generate IDs
    run_id = f"ION-{datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
    job_id = f"job-{uuid.uuid4().hex}"

    # Convert request to recipe dict
    recipe = request.dict()

    # Validate recipe
    validation = validate_ion_recipe(recipe)
    if not validation["valid"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": "Recipe validation failed",
                "errors": validation["errors"],
                "warnings": validation["warnings"],
            },
        )

    # Create job record
    job = Job(
        id=job_id,
        run_id=run_id,
        org_id=user.org_id,
        job_type=JobType.ION_IMPLANT,
        user_id=user.user_id,
        recipe_data=recipe,
    )

    JobStore.create_job(job)

    # Enqueue Celery task. The job is already committed to the JobStore above,
    # so a broker outage must not 500 this request — the run really is queued,
    # only the worker wasn't notified. (best_effort logs the failure.)
    best_effort(
        lambda: execute_ion_run.apply_async(
            kwargs={
                "job_id": job_id,
                "run_id": run_id,
                "org_id": user.org_id,
                "recipe": recipe,
                "user_id": user.user_id,
            },
            task_id=job_id,
        ),
        f"apply_async(ion, {job_id})",
    )

    # Audit log
    AuditLogger.log_access(
        user=user,
        resource_type="ion_run",
        resource_id=run_id,
        action="create",
        success=True,
        metadata={
            "species": request.species,
            "energy_kev": request.energy_kev,
            "dose_atoms_cm2": request.dose_atoms_cm2,
        },
    )

    return IonRunResponse(
        run_id=run_id,
        job_id=job_id,
        status="queued",
        created_at=job.created_at,
        message=f"Ion implantation run {run_id} created and queued for execution",
    )


@router.get(
    "/runs/{run_id}",
    response_model=IonRunStatus,
    summary="Get ion run status",
    description="""
    Get status and results for an ion implantation run.

    Returns job status, progress, telemetry, SPC alerts, VM predictions,
    and artifacts (if completed).

    **Required permission**: `ion:view_run`

    **Status values**:
    - `queued`: Waiting to start
    - `running`: Currently executing
    - `completed`: Finished successfully
    - `failed`: Encountered an error
    - `cancelled`: Cancelled by user

    **Results** (if completed):
    - Final dose and error %
    - VM predictions (sheet resistance, junction depth, activation)
    - SPC alerts
    - Artifacts (2D profiles, charts, logs)
    """,
)
async def get_ion_run(
    run_id: str,
    user: User = Depends(require_permission(Permission.ION_VIEW_RUN)),
) -> IonRunStatus:
    """Get ion run status and results."""

    # Find job by run_id
    job = JobStore.get_job_by_run_id(run_id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ion run {run_id} not found",
        )

    # Check org access
    require_org_access(job.org_id, user)

    # Calculate duration
    duration = None
    if job.started_at and job.completed_at:
        duration = (job.completed_at - job.started_at).total_seconds()

    # Extract results from metadata
    metadata = job.metadata or {}
    final_dose = metadata.get("final_dose_atoms_cm2")
    dose_error_pct = metadata.get("dose_error_pct")
    vm_prediction = metadata.get("vm_prediction")
    spc_alerts_count = metadata.get("spc_alerts_count")

    # Audit log
    AuditLogger.log_access(
        user=user,
        resource_type="ion_run",
        resource_id=run_id,
        action="view",
        success=True,
    )

    return IonRunStatus(
        run_id=run_id,
        job_id=job.id,
        status=job.status.value,
        progress=job.progress,
        current_step=job.current_step,
        recipe=job.recipe_data,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        duration_seconds=duration,
        final_dose_atoms_cm2=final_dose,
        dose_error_pct=dose_error_pct,
        vm_prediction=vm_prediction,
        spc_alerts_count=spc_alerts_count,
        logs_uri=job.logs_uri,
        artifacts=job.artifacts,
        error_message=job.error_message,
    )


@router.get(
    "/runs",
    response_model=List[IonRunStatus],
    summary="List ion runs",
    description="""
    List ion implantation runs for the authenticated user's organization.

    Supports filtering and pagination.

    **Required permission**: `ion:view_run`

    **Query parameters**:
    - `status`: Filter by job status (queued, running, completed, failed, cancelled)
    - `limit`: Maximum number of results (default: 50, max: 100)
    - `offset`: Number of results to skip (default: 0)
    """,
)
async def list_ion_runs(
    status: Optional[str] = Query(None, description="Filter by status"),
    limit: int = Query(50, ge=1, le=100, description="Results per page"),
    offset: int = Query(0, ge=0, description="Results to skip"),
    user: User = Depends(require_permission(Permission.ION_VIEW_RUN)),
) -> List[IonRunStatus]:
    """List ion runs for user's organization."""

    # Parse status filter
    status_filter = None
    if status:
        try:
            from app.models.job import JobStatus as JobStatusEnum

            status_filter = JobStatusEnum(status)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status: {status}",
            )

    # Query jobs
    jobs = JobStore.list_jobs(
        org_id=user.org_id,
        job_type=JobType.ION_IMPLANT,
        status=status_filter,
        limit=limit,
        offset=offset,
    )

    # Convert to response format
    results = []
    for job in jobs:
        duration = None
        if job.started_at and job.completed_at:
            duration = (job.completed_at - job.started_at).total_seconds()

        metadata = job.metadata or {}

        results.append(
            IonRunStatus(
                run_id=job.run_id,
                job_id=job.id,
                status=job.status.value,
                progress=job.progress,
                current_step=job.current_step,
                recipe=job.recipe_data,
                created_at=job.created_at,
                started_at=job.started_at,
                completed_at=job.completed_at,
                duration_seconds=duration,
                final_dose_atoms_cm2=metadata.get("final_dose_atoms_cm2"),
                dose_error_pct=metadata.get("dose_error_pct"),
                vm_prediction=metadata.get("vm_prediction"),
                spc_alerts_count=metadata.get("spc_alerts_count"),
                logs_uri=job.logs_uri,
                artifacts=job.artifacts,
                error_message=job.error_message,
            )
        )

    return results


@router.post(
    "/simulate/dose_profile",
    response_model=DoseProfileResponse,
    summary="Simulate dose profile",
    description="""
    Calculate 1D depth profile and 2D lateral profile (SRIM-like).

    This is a synchronous calculation that returns immediately.
    Use this for dose profile visualization and planning.

    **Required permission**: `ion:simulate`

    **Returns**:
    - **1D profile**: Concentration vs depth with projected range and straggle
    - **2D profile**: Lateral dose distribution across wafer

    **Note**: This uses physics-based models (LSS theory) for fast estimation.
    For production, consider SRIM or detailed Monte Carlo simulations.
    """,
)
async def simulate_dose_profile_endpoint(
    request: DoseProfileRequest,
    user: User = Depends(require_permission(Permission.ION_SIMULATE)),
) -> DoseProfileResponse:
    """Simulate ion implantation dose profile."""

    # Run synchronous simulation
    result = simulate_dose_profile(
        species=request.species,
        energy_kev=request.energy_kev,
        dose_atoms_cm2=request.dose_atoms_cm2,
        tilt_deg=request.tilt_deg,
        twist_deg=request.twist_deg,
    )

    # Audit log
    AuditLogger.log_access(
        user=user,
        resource_type="ion_simulation",
        resource_id=f"{request.species}_{request.energy_kev}keV",
        action="simulate",
        success=True,
        metadata={
            "species": request.species,
            "energy_kev": request.energy_kev,
        },
    )

    return DoseProfileResponse(
        profile_1d=result["profile_1d"],
        profile_2d=result["profile_2d"],
        metadata=result["metadata"],
    )


@router.delete(
    "/runs/{run_id}",
    status_code=status.HTTP_200_OK,
    summary="Cancel ion run",
    description="""
    Cancel a running ion implantation job.

    **Required permission**: `ion:cancel_run`

    **Note**: Cancellation is graceful. The job will complete its current
    step before stopping. Status will change to `cancelled`.
    """,
)
async def cancel_ion_run(
    run_id: str,
    user: User = Depends(require_permission(Permission.ION_CANCEL_RUN)),
) -> dict:
    """Cancel a running ion run."""

    # Find job
    job = JobStore.get_job_by_run_id(run_id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ion run {run_id} not found",
        )

    # Check org access
    require_org_access(job.org_id, user)

    # Check if cancellable
    from app.models.job import JobStatus as JobStatusEnum

    if job.status not in [JobStatusEnum.QUEUED, JobStatusEnum.RUNNING]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot cancel job in status: {job.status.value}",
        )

    # Mark as cancelled
    JobStore.update_job(
        job.id,
        status=JobStatusEnum.CANCELLED,
        completed_at=datetime.utcnow(),
    )

    # Revoke Celery task. The job is already marked CANCELLED in the JobStore,
    # so a broker outage must not 500 this request.
    from app.celery_app import celery_app

    best_effort(
        lambda: celery_app.control.revoke(job.id, terminate=True),
        f"revoke({job.id})",
    )

    # Audit log
    AuditLogger.log_access(
        user=user,
        resource_type="ion_run",
        resource_id=run_id,
        action="cancel",
        success=True,
    )

    return {
        "run_id": run_id,
        "status": "cancelled",
        "message": f"Ion run {run_id} has been cancelled",
    }


@router.get(
    "/dose-profiles/{profile_id}",
    summary="Get dose profile details",
    description="""
    Get detailed dose profile data for a specific implant.

    **Required permission**: `ion:view_run`

    **Returns**:
    - Ion beam parameters (species, energy, dose, tilt/twist)
    - SRIM simulation results (projected range, straggle)
    - Damage metrics
    - Beam uniformity data
    - Wafer map and SIMS profile URIs
    """,
)
async def get_dose_profile(
    profile_id: str,
    user: User = Depends(require_permission(Permission.ION_VIEW_RUN)),
) -> dict:
    """Get dose profile details."""
    from uuid import UUID
    from services.shared.db.deps import get_db
    from services.shared.db.models import ImplantDoseProfile

    db = next(get_db())
    # process_control uses its own (claim-only) auth, so unlike the
    # shared get_current_user it never pinned the RLS tenant GUC — every
    # tenant-scoped query then returned zero rows (RLS fail-closed). Pin
    # it to the caller's org so these reads actually see their data.
    set_session_tenant(db, str(user.org_id))

    try:
        profile = (
            db.query(ImplantDoseProfile)
            .filter(
                ImplantDoseProfile.id == UUID(profile_id), ImplantDoseProfile.is_deleted == False
            )
            .first()
        )

        if not profile:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dose profile {profile_id} not found",
            )

        # Check org access
        require_org_access(profile.organization_id, user)

        # Audit log
        AuditLogger.log_access(
            user=user,
            resource_type="dose_profile",
            resource_id=profile_id,
            action="view",
            success=True,
        )

        return {
            "id": str(profile.id),
            "run_id": str(profile.run_id),
            "organization_id": str(profile.organization_id),
            "ion_species": profile.ion_species,
            "isotope": profile.isotope,
            "energy_keV": profile.energy_keV,
            "tilt_deg": profile.tilt_deg,
            "twist_deg": profile.twist_deg,
            "dose_cm2": profile.dose_cm2,
            "projected_range_nm": profile.projected_range_nm,
            "straggle_nm": profile.straggle_nm,
            "channeling_metric": profile.channeling_metric,
            "damage_metrics": profile.damage_metrics,
            "beam_uniformity": profile.beam_uniformity,
            "wafer_map_uri": profile.wafer_map_uri,
            "sims_profile_uri": profile.sims_profile_uri,
            "created_at": profile.created_at,
            "updated_at": profile.updated_at,
        }

    finally:
        db.close()


@router.get(
    "/dose-profiles",
    summary="List dose profiles",
    description="""
    List dose profiles with filtering options.

    **Required permission**: `ion:view_run`

    **Query parameters**:
    - `species`: Filter by ion species (B, P, As, BF2, etc.)
    - `min_energy_keV`: Minimum energy filter
    - `max_energy_keV`: Maximum energy filter
    - `limit`: Maximum number of results (default: 50, max: 100)
    - `offset`: Number of results to skip (default: 0)
    """,
)
async def list_dose_profiles(
    species: Optional[str] = Query(None, description="Filter by ion species"),
    min_energy_keV: Optional[float] = Query(None, description="Minimum energy"),
    max_energy_keV: Optional[float] = Query(None, description="Maximum energy"),
    limit: int = Query(50, ge=1, le=100, description="Results per page"),
    offset: int = Query(0, ge=0, description="Results to skip"),
    user: User = Depends(require_permission(Permission.ION_VIEW_RUN)),
) -> List[dict]:
    """List dose profiles for user's organization."""
    from services.shared.db.deps import get_db
    from services.shared.db.models import ImplantDoseProfile

    db = next(get_db())
    # process_control uses its own (claim-only) auth, so unlike the
    # shared get_current_user it never pinned the RLS tenant GUC — every
    # tenant-scoped query then returned zero rows (RLS fail-closed). Pin
    # it to the caller's org so these reads actually see their data.
    set_session_tenant(db, str(user.org_id))

    try:
        query = db.query(ImplantDoseProfile).filter(
            ImplantDoseProfile.organization_id == uuid.UUID(user.org_id),
            ImplantDoseProfile.is_deleted == False,
        )

        # Apply filters
        if species:
            query = query.filter(ImplantDoseProfile.ion_species == species.upper())

        if min_energy_keV is not None:
            query = query.filter(ImplantDoseProfile.energy_keV >= min_energy_keV)

        if max_energy_keV is not None:
            query = query.filter(ImplantDoseProfile.energy_keV <= max_energy_keV)

        # Apply pagination
        profiles = (
            query.order_by(ImplantDoseProfile.created_at.desc()).limit(limit).offset(offset).all()
        )

        results = []
        for profile in profiles:
            results.append(
                {
                    "id": str(profile.id),
                    "run_id": str(profile.run_id),
                    "ion_species": profile.ion_species,
                    "energy_keV": profile.energy_keV,
                    "dose_cm2": profile.dose_cm2,
                    "projected_range_nm": profile.projected_range_nm,
                    "straggle_nm": profile.straggle_nm,
                    "created_at": profile.created_at,
                }
            )

        return results

    finally:
        db.close()


@router.get(
    "/runs/{run_id}/telemetry",
    summary="Get run telemetry data",
    description="""
    Get real-time telemetry data for an ion implantation run.

    **Required permission**: `ion:view_run`

    **Returns**:
    - Time-series beam current, pressure, acceleration voltage
    - Beam steering data
    - Dose accumulation over time
    - Faraday cup measurements
    - Gas flow data

    **Query parameters**:
    - `start_time`: Filter telemetry after this timestamp (ISO format)
    - `end_time`: Filter telemetry before this timestamp (ISO format)
    - `limit`: Maximum number of points (default: 1000, max: 10000)
    """,
)
async def get_run_telemetry(
    run_id: str,
    start_time: Optional[datetime] = Query(None, description="Start time filter"),
    end_time: Optional[datetime] = Query(None, description="End time filter"),
    limit: int = Query(1000, ge=1, le=10000, description="Max data points"),
    user: User = Depends(require_permission(Permission.ION_VIEW_RUN)),
) -> dict:
    """Get telemetry data for an ion run."""
    from uuid import UUID
    from services.shared.db.deps import get_db
    from services.shared.db.models import ImplantTelemetry, ImplantDoseProfile

    db = next(get_db())
    # process_control uses its own (claim-only) auth, so unlike the
    # shared get_current_user it never pinned the RLS tenant GUC — every
    # tenant-scoped query then returned zero rows (RLS fail-closed). Pin
    # it to the caller's org so these reads actually see their data.
    set_session_tenant(db, str(user.org_id))

    try:
        # Find profile by run_id
        profile = (
            db.query(ImplantDoseProfile)
            .filter(
                ImplantDoseProfile.run_id == UUID(run_id), ImplantDoseProfile.is_deleted == False
            )
            .first()
        )

        if not profile:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No dose profile found for run {run_id}",
            )

        # Check org access
        require_org_access(profile.organization_id, user)

        # Query telemetry
        query = db.query(ImplantTelemetry).filter(ImplantTelemetry.run_id == UUID(run_id))

        if start_time:
            query = query.filter(ImplantTelemetry.ts >= start_time)

        if end_time:
            query = query.filter(ImplantTelemetry.ts <= end_time)

        telemetry = query.order_by(ImplantTelemetry.ts).limit(limit).all()

        # Audit log
        AuditLogger.log_access(
            user=user,
            resource_type="ion_telemetry",
            resource_id=run_id,
            action="view",
            success=True,
        )

        # Convert to time series
        data = {
            "run_id": run_id,
            "profile_id": str(profile.id),
            "count": len(telemetry),
            "data": [
                {
                    "timestamp": t.ts.isoformat(),
                    "beam_current_mA": t.beam_current_mA,
                    "pressure_mTorr": t.pressure_mTorr,
                    "accel_voltage_kV": t.accel_voltage_kV,
                    "analyzer_magnet_T": t.analyzer_magnet_T,
                    "steering_X": t.steering_X,
                    "steering_Y": t.steering_Y,
                    "dose_count_C_cm2": t.dose_count_C_cm2,
                    "beam_profile_uri": t.beam_profile_uri,
                    "faraday_currents": t.faraday_currents,
                    "gas_flows": t.gas_flows,
                }
                for t in telemetry
            ],
        }

        return data

    finally:
        db.close()


@router.post(
    "/calculate-range",
    summary="Calculate projected range and straggle",
    description="""
    Calculate ion implantation projected range (Rp) and straggle (ΔRp) using LSS theory.

    This is a fast physics-based calculation for quick estimation.
    For production, consider using full SRIM/TRIM Monte Carlo simulations.

    **Required permission**: `ion:simulate`

    **Returns**:
    - Projected range (Rp) in nanometers
    - Longitudinal straggle (ΔRp) in nanometers
    - Lateral straggle in nanometers
    - Estimated peak concentration (atoms/cm³)

    **Note**: Results are approximations based on LSS theory and empirical tables.
    Accuracy is typically ±10-20% compared to SRIM.
    """,
)
async def calculate_range(
    species: str = Query(..., description="Ion species (B, P, As, BF2, Sb, In)"),
    energy_keV: float = Query(..., ge=1, le=200, description="Implant energy (keV)"),
    target_material: str = Query("Si", description="Target material (Si, SiO2, Si3N4)"),
    user: User = Depends(require_permission(Permission.ION_SIMULATE)),
) -> dict:
    """Calculate projected range and straggle using LSS theory."""
    from app.models.ion_range import calculate_projected_range

    try:
        result = calculate_projected_range(
            species=species.upper(),
            energy_keV=energy_keV,
            target_material=target_material,
        )

        # Audit log
        AuditLogger.log_access(
            user=user,
            resource_type="range_calculation",
            resource_id=f"{species}_{energy_keV}keV",
            action="calculate",
            success=True,
            metadata={
                "species": species,
                "energy_keV": energy_keV,
                "target_material": target_material,
            },
        )

        return result

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@router.get(
    "/spc/alerts",
    summary="Get SPC alerts for ion implantation",
    description="""
    Get Statistical Process Control alerts for ion implantation processes.

    **Required permission**: `ion:view_run`

    **Query parameters**:
    - `start_date`: Filter alerts after this date
    - `end_date`: Filter alerts before this date
    - `acknowledged`: Filter by acknowledgement status (true/false)
    - `limit`: Maximum number of alerts (default: 50, max: 200)

    **Returns**:
    - SPC alerts with violation details
    - Alert type and severity
    - Acknowledgement status
    """,
)
async def get_spc_alerts(
    start_date: Optional[datetime] = Query(None, description="Start date filter"),
    end_date: Optional[datetime] = Query(None, description="End date filter"),
    acknowledged: Optional[bool] = Query(None, description="Acknowledgement filter"),
    limit: int = Query(50, ge=1, le=200, description="Max alerts"),
    user: User = Depends(require_permission(Permission.ION_VIEW_RUN)),
) -> List[dict]:
    """Get SPC alerts for ion implantation."""
    from services.shared.db.deps import get_db
    from services.shared.db.models import SPCAlert

    db = next(get_db())
    # process_control uses its own (claim-only) auth, so unlike the
    # shared get_current_user it never pinned the RLS tenant GUC — every
    # tenant-scoped query then returned zero rows (RLS fail-closed). Pin
    # it to the caller's org so these reads actually see their data.
    set_session_tenant(db, str(user.org_id))

    try:
        # Query SPC alerts for ion implantation
        query = (
            db.query(SPCAlert)
            .join(SPCAlert.series)
            .filter(
                SPCAlert.series.has(organization_id=uuid.UUID(user.org_id)),
                SPCAlert.series.has(entity_type="ion_implant"),
            )
        )

        # Apply filters
        if start_date:
            query = query.filter(SPCAlert.opened_at >= start_date)

        if end_date:
            query = query.filter(SPCAlert.opened_at <= end_date)

        if acknowledged is not None:
            query = query.filter(SPCAlert.acknowledged == acknowledged)

        alerts = query.order_by(SPCAlert.opened_at.desc()).limit(limit).all()

        results = []
        for alert in alerts:
            results.append(
                {
                    "id": str(alert.id),
                    "series_id": str(alert.series_id),
                    "timestamp": alert.opened_at,
                    "alert_type": alert.alert_type,
                    "rule_violated": alert.rule_violated,
                    "description": alert.description,
                    "severity": alert.severity,
                    "acknowledged": alert.acknowledged,
                    "acknowledged_by": (
                        str(alert.acknowledged_by) if alert.acknowledged_by else None
                    ),
                    "acknowledged_at": alert.acknowledged_at,
                    "resolution_notes": alert.resolution_notes,
                }
            )

        return results

    finally:
        db.close()


@router.post(
    "/spc/alerts/{alert_id}/acknowledge",
    summary="Acknowledge SPC alert",
    description="""
    Acknowledge an SPC alert with optional resolution notes.

    **Required permission**: `ion:manage_spc`
    """,
)
async def acknowledge_spc_alert(
    alert_id: str,
    resolution_notes: Optional[str] = None,
    user: User = Depends(require_permission(Permission.ION_MANAGE_SPC)),
) -> dict:
    """Acknowledge an SPC alert."""
    from uuid import UUID
    from services.shared.db.deps import get_db
    from services.shared.db.models import SPCAlert

    db = next(get_db())
    # process_control uses its own (claim-only) auth, so unlike the
    # shared get_current_user it never pinned the RLS tenant GUC — every
    # tenant-scoped query then returned zero rows (RLS fail-closed). Pin
    # it to the caller's org so these reads actually see their data.
    set_session_tenant(db, str(user.org_id))

    try:
        alert = db.query(SPCAlert).filter(SPCAlert.id == UUID(alert_id)).first()

        if not alert:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Alert {alert_id} not found",
            )

        # Update alert
        alert.acknowledged = True
        alert.acknowledged_by = user.user_id
        alert.acknowledged_at = datetime.utcnow()
        if resolution_notes:
            alert.resolution_notes = resolution_notes

        db.commit()

        # Audit log
        AuditLogger.log_access(
            user=user,
            resource_type="spc_alert",
            resource_id=alert_id,
            action="acknowledge",
            success=True,
        )

        return {
            "alert_id": alert_id,
            "status": "acknowledged",
            "acknowledged_by": str(user.user_id),
            "acknowledged_at": alert.acknowledged_at.isoformat(),
        }

    finally:
        db.close()


# Export
__all__ = ["router"]

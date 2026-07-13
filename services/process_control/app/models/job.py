"""Job models for background task tracking.

Tracks Celery tasks with progress, status, logs, and artifacts.

Phase 1.2: the JobStore is DB-backed (table ``pc_jobs``) whenever a
DATABASE_URL is configured. That is what makes job state visible ACROSS
processes — the API that enqueues a run and the Celery worker that executes
it are separate processes (separate containers in compose), so the previous
class-level dict meant the API could never see a worker's progress updates,
and every job vanished on restart. The dict backend remains for hermetic
unit tests (and is selected automatically when no DATABASE_URL is set).
"""

import contextlib
import logging
import os
import uuid as _uuid
from datetime import datetime
from enum import Enum as PyEnum
from typing import Iterator, Optional, Dict, List, Any

from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, Float, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

from services.shared.db.base import Base
from services.shared.db.types import UUIDCompat

logger = logging.getLogger(__name__)

_JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")

# ============================================================================
# Enums
# ============================================================================


class JobStatus(str, PyEnum):
    """Job execution status."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


class JobType(str, PyEnum):
    """Type of job."""

    ION_IMPLANT = "ion_implant"
    RTP = "rtp"
    SIMULATION = "simulation"
    CALIBRATION = "calibration"


# ============================================================================
# Database Models
# ============================================================================


class Job:
    """Job record for tracking background tasks.

    Note: This is a plain Python class. In production, inherit from SQLAlchemy Base.
    """

    def __init__(
        self,
        id: str,
        run_id: str,
        org_id: str,
        job_type: JobType,
        user_id: str,
        recipe_data: Dict,
        status: JobStatus = JobStatus.QUEUED,
    ):
        self.id = id
        self.run_id = run_id
        self.org_id = org_id
        self.job_type = job_type
        self.user_id = user_id
        self.status = status
        self.progress = 0.0
        self.current_step = "Initializing"
        self.recipe_data = recipe_data
        self.started_at = None
        self.completed_at = None
        self.error_message = None
        self.retry_count = 0
        self.logs_uri = None
        self.artifacts = []
        self.metadata = {}
        self.created_at = datetime.utcnow()
        self.updated_at = datetime.utcnow()


# ============================================================================
# Pydantic Models (API Schemas)
# ============================================================================


class JobResponse(BaseModel):
    """Response for job creation."""

    run_id: str
    job_id: str
    status: JobStatus
    created_at: datetime


class JobProgress(BaseModel):
    """Job progress update."""

    job_id: str
    status: JobStatus
    progress: float = Field(ge=0.0, le=100.0)
    current_step: str
    started_at: Optional[datetime] = None
    estimated_completion: Optional[datetime] = None


class JobStatusResponse(BaseModel):
    """Full job status."""

    job_id: str
    run_id: str
    job_type: JobType
    status: JobStatus
    progress: float
    current_step: str

    # Timing
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None

    # Results
    error_message: Optional[str] = None
    retry_count: int = 0
    logs_uri: Optional[str] = None
    artifacts: List[Dict[str, str]] = Field(default_factory=list)

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)


class JobListResponse(BaseModel):
    """List of jobs with pagination."""

    jobs: List[JobStatusResponse]
    total: int
    page: int
    page_size: int
    has_more: bool


class CancelJobResponse(BaseModel):
    """Response for job cancellation."""

    job_id: str
    status: JobStatus
    message: str


# ============================================================================
# Persistent job record (table: pc_jobs)
# ============================================================================


class ProcessJobRecord(Base):
    """One background job (ion implant / RTP / …) as persisted state.

    Mirrors the plain ``Job`` class 1:1; ``JobStore`` maps between them at
    the read/write boundary. Tenant-scoped via ``organization_id`` under the
    same ``tenant_isolation`` RLS policy as the other pc tables
    (migration 0016).
    """

    __tablename__ = "pc_jobs"
    __table_args__ = {"extend_existing": True}

    id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False, index=True)
    organization_id = Column(UUIDCompat(), nullable=False, index=True)
    user_id = Column(String(64), nullable=False)
    job_type = Column(String(32), nullable=False)
    status = Column(String(16), nullable=False, index=True)
    progress = Column(Float, nullable=False, default=0.0)
    current_step = Column(String(256), nullable=False, default="Initializing")
    recipe_data = Column(_JSON_TYPE, nullable=False, default=dict)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    error_message = Column(Text, nullable=True)
    retry_count = Column(Integer, nullable=False, default=0)
    logs_uri = Column(String(512), nullable=True)
    artifacts = Column(_JSON_TYPE, nullable=False, default=list)
    job_metadata = Column(_JSON_TYPE, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)


def _job_to_record(job: "Job") -> ProcessJobRecord:
    return ProcessJobRecord(
        id=job.id,
        run_id=job.run_id,
        organization_id=_uuid.UUID(str(job.org_id)),
        user_id=str(job.user_id),
        job_type=job.job_type.value if isinstance(job.job_type, JobType) else str(job.job_type),
        status=job.status.value if isinstance(job.status, JobStatus) else str(job.status),
        progress=job.progress,
        current_step=job.current_step,
        recipe_data=_json_safe(job.recipe_data or {}),
        started_at=job.started_at,
        completed_at=job.completed_at,
        error_message=job.error_message,
        retry_count=job.retry_count,
        logs_uri=job.logs_uri,
        artifacts=_json_safe(job.artifacts or []),
        job_metadata=_json_safe(job.metadata or {}),
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def _record_to_job(rec: ProcessJobRecord) -> "Job":
    job = Job(
        id=rec.id,
        run_id=rec.run_id,
        org_id=str(rec.organization_id),
        job_type=JobType(rec.job_type),
        user_id=rec.user_id,
        recipe_data=rec.recipe_data or {},
        status=JobStatus(rec.status),
    )
    job.progress = rec.progress
    job.current_step = rec.current_step
    job.started_at = rec.started_at
    job.completed_at = rec.completed_at
    job.error_message = rec.error_message
    job.retry_count = rec.retry_count
    job.logs_uri = rec.logs_uri
    job.artifacts = rec.artifacts or []
    job.metadata = rec.job_metadata or {}
    job.created_at = rec.created_at
    job.updated_at = rec.updated_at
    return job


def _json_safe(value: Any) -> Any:
    """Recursively coerce a value into JSON-native form for the JSONB columns.

    Task code freely puts numpy arrays/scalars and datetimes into job
    metadata/artifacts (e.g. R2R lamp-power trims); psycopg's JSONB adapter
    rejects those, and a failed flush would take the whole status update
    down with it. Duck-typed (`tolist`) so this module needs no numpy import.
    """
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "tolist"):  # numpy array or scalar
        return value.tolist()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, PyEnum):
        return value.value
    return value


# Job attribute -> pc_jobs column, for update_job(**kwargs) passthrough.
_UPDATABLE_COLUMNS = {
    "status": "status",
    "progress": "progress",
    "current_step": "current_step",
    "started_at": "started_at",
    "completed_at": "completed_at",
    "error_message": "error_message",
    "retry_count": "retry_count",
    "logs_uri": "logs_uri",
    "artifacts": "artifacts",
    "metadata": "job_metadata",
    "recipe_data": "recipe_data",
}


# ============================================================================
# In-Memory Job Store (for development)
# ============================================================================


class JobStore:
    """Job storage facade — DB-backed when a database is configured.

    Backend selection (evaluated per call — cheap, and lets tests flip it):
      * ``PC_JOBSTORE_BACKEND=db|memory`` forces a backend explicitly.
      * default: **db** when ``DATABASE_URL`` is set (dev stack, compose,
        Celery worker), **memory** otherwise (hermetic unit tests).

    The DB backend is the load-bearing part: API and worker are separate
    processes, so only shared storage lets ``/jobs/{id}`` reflect the
    progress a worker writes. The memory backend keeps the pre-1.2 dict
    semantics for tests that run without any database.
    """

    _jobs: Dict[str, Job] = {}  # memory-backend storage
    _session_factory = None  # test override; None -> shared SessionLocal

    # -- backend plumbing ---------------------------------------------------

    @classmethod
    def configure(cls, session_factory=None) -> None:
        """Point the DB backend at a custom session factory (tests)."""
        cls._session_factory = session_factory

    @classmethod
    def _use_db(cls) -> bool:
        forced = os.getenv("PC_JOBSTORE_BACKEND", "").lower()
        if forced in ("db", "memory"):
            return forced == "db"
        return bool(os.getenv("DATABASE_URL"))

    @classmethod
    @contextlib.contextmanager
    def _session(cls) -> Iterator[Session]:
        """One store call = one transaction, in admin-tenancy mode.

        Admin mode because store calls happen outside any request scope
        (Celery workers have no per-request org GUC); org scoping is applied
        explicitly by the ``org_id`` filters below, exactly as the routers
        pass them.
        """
        if cls._session_factory is not None:
            db = cls._session_factory()
        else:
            from services.shared.db.base import SessionLocal

            db = SessionLocal()
        from services.shared.tenancy import with_admin_tenancy

        try:
            with with_admin_tenancy(db):
                yield db
                db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    # -- API ------------------------------------------------------------

    @classmethod
    def create_job(cls, job: Job) -> Job:
        """Create a new job."""
        if cls._use_db():
            with cls._session() as db:
                db.add(_job_to_record(job))
            return job
        cls._jobs[job.id] = job
        return job

    @classmethod
    def get_job(cls, job_id: str) -> Optional[Job]:
        """Get job by ID."""
        if cls._use_db():
            with cls._session() as db:
                rec = db.get(ProcessJobRecord, job_id)
                return _record_to_job(rec) if rec else None
        return cls._jobs.get(job_id)

    @classmethod
    def get_job_by_run_id(cls, run_id: str) -> Optional[Job]:
        """Get job by run ID."""
        if cls._use_db():
            with cls._session() as db:
                rec = (
                    db.query(ProcessJobRecord)
                    .filter(ProcessJobRecord.run_id == run_id)
                    .order_by(ProcessJobRecord.created_at.desc())
                    .first()
                )
                return _record_to_job(rec) if rec else None
        for job in cls._jobs.values():
            if job.run_id == run_id:
                return job
        return None

    @classmethod
    def update_job(cls, job_id: str, **kwargs) -> Optional[Job]:
        """Update job fields."""
        if cls._use_db():
            with cls._session() as db:
                rec = db.get(ProcessJobRecord, job_id)
                if rec is None:
                    return None
                for key, value in kwargs.items():
                    column = _UPDATABLE_COLUMNS.get(key)
                    if column is None:
                        logger.warning("update_job: ignoring unknown field %r", key)
                        continue
                    if isinstance(value, (JobStatus, JobType)):
                        value = value.value
                    if column in ("recipe_data", "artifacts", "job_metadata"):
                        value = _json_safe(value)
                    setattr(rec, column, value)
                rec.updated_at = datetime.utcnow()
                db.flush()
                return _record_to_job(rec)
        job = cls._jobs.get(job_id)
        if job:
            for key, value in kwargs.items():
                setattr(job, key, value)
            job.updated_at = datetime.utcnow()
        return job

    @classmethod
    def list_jobs(
        cls,
        org_id: Optional[str] = None,
        job_type: Optional[JobType] = None,
        status: Optional[JobStatus] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Job]:
        """List jobs with filters, newest first."""
        if cls._use_db():
            with cls._session() as db:
                query = cls._filtered_query(db, org_id, job_type, status)
                rows = (
                    query.order_by(ProcessJobRecord.created_at.desc())
                    .offset(offset)
                    .limit(limit)
                    .all()
                )
                return [_record_to_job(r) for r in rows]
        jobs = list(cls._jobs.values())

        # Filter
        if org_id:
            jobs = [j for j in jobs if j.org_id == org_id]
        if job_type:
            jobs = [j for j in jobs if j.job_type == job_type]
        if status:
            jobs = [j for j in jobs if j.status == status]

        # Sort by created_at descending
        jobs.sort(key=lambda j: j.created_at, reverse=True)

        # Paginate
        return jobs[offset : offset + limit]

    @classmethod
    def count_jobs(
        cls,
        org_id: Optional[str] = None,
        job_type: Optional[JobType] = None,
        status: Optional[JobStatus] = None,
    ) -> int:
        """Count jobs with filters."""
        if cls._use_db():
            with cls._session() as db:
                return cls._filtered_query(db, org_id, job_type, status).count()
        jobs = list(cls._jobs.values())

        if org_id:
            jobs = [j for j in jobs if j.org_id == org_id]
        if job_type:
            jobs = [j for j in jobs if j.job_type == job_type]
        if status:
            jobs = [j for j in jobs if j.status == status]

        return len(jobs)

    @classmethod
    def _filtered_query(
        cls,
        db: Session,
        org_id: Optional[str],
        job_type: Optional[JobType],
        status: Optional[JobStatus],
    ):
        query = db.query(ProcessJobRecord)
        if org_id:
            query = query.filter(ProcessJobRecord.organization_id == _uuid.UUID(str(org_id)))
        if job_type:
            query = query.filter(
                ProcessJobRecord.job_type
                == (job_type.value if isinstance(job_type, JobType) else str(job_type))
            )
        if status:
            query = query.filter(
                ProcessJobRecord.status
                == (status.value if isinstance(status, JobStatus) else str(status))
            )
        return query


# ============================================================================
# Helper Functions
# ============================================================================


def job_to_response(job: Job) -> JobStatusResponse:
    """Convert Job model to JobStatusResponse."""
    duration = None
    if job.started_at and job.completed_at:
        duration = (job.completed_at - job.started_at).total_seconds()

    return JobStatusResponse(
        job_id=job.id,
        run_id=job.run_id,
        job_type=job.job_type,
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        duration_seconds=duration,
        error_message=job.error_message,
        retry_count=job.retry_count,
        logs_uri=job.logs_uri,
        artifacts=job.artifacts,
        metadata=job.metadata,
    )


# Export
__all__ = [
    "JobStatus",  # Enum
    "JobType",  # Enum
    "Job",
    "JobResponse",
    "JobProgress",
    "JobStatusResponse",  # Pydantic model
    "JobListResponse",
    "CancelJobResponse",
    "JobStore",
    "job_to_response",
]

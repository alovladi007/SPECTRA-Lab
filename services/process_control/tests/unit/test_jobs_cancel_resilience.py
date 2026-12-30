"""Unit tests: job cancel must survive a Celery broker outage.

The orchestrator's in-memory JobStore is the source of truth for a job's
state; the Celery broker control call (`celery_app.control.revoke`) is a
best-effort side effect. Before the fix in
services/process_control/app/routers/jobs.py, a broker/transport failure
(kombu's redis transport failing to import, Redis down, ...) turned a
*successful* cancel into a 500 — even though the job state had already
been committed. The Batch Job Manager UI's Cancel button calls this
endpoint directly, so the regression would surface as a user-facing 500.

This test is deliberately self-contained: the jobs router uses the
PC-local token auth + the in-memory JobStore and touches NO database, so
we mount just that router on a throwaway app and avoid the shared SQLite
test engine entirely (the pc-local SQLAlchemy models don't compile their
raw UUID columns on SQLite).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# app.auth reads JWT_SECRET_KEY at import time; set it before importing.
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-pc-unit-tests")

# process_control uses `from app.X` imports (Docker WORKDIR=/app); tests run
# from the repo root, so put services/process_control on sys.path first.
_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.auth import Role, create_access_token  # noqa: E402
from app.models.job import Job, JobStatus, JobStore, JobType  # noqa: E402
from app.routers.jobs import router as jobs_router  # noqa: E402

from services.process_control.tests.unit.account_directory import (  # noqa: E402
    ACTORS,
    ORGANIZATION,
    install_directory,
)

pytestmark = pytest.mark.unit

ORG_ID = ORGANIZATION


@pytest.fixture
def client(monkeypatch):
    # This router fixture never creates pc_jobs, even when a developer
    # has a database configured for the rest of the stack.
    monkeypatch.setenv("PC_JOBSTORE_BACKEND", "memory")
    app = FastAPI()
    engine = install_directory(app)
    app.include_router(jobs_router)
    JobStore._jobs.clear()
    try:
        yield TestClient(app)
    finally:
        engine.dispose()
        JobStore._jobs.clear()


def _auth(role: Role = Role.ENGINEER) -> dict:
    token = create_access_token(
        user_id=ACTORS[role],
        email="cancel@test.local",
        org_id=ORG_ID,
        role=role,
    )
    return {"Authorization": f"Bearer {token}"}


def _seed_job(status_value: JobStatus, job_id: str = "job-cancel-1") -> Job:
    job = Job(
        id=job_id,
        run_id="ION-CANCEL-TEST",
        org_id=ORG_ID,
        job_type=JobType.ION_IMPLANT,
        user_id=ACTORS[Role.ENGINEER],
        recipe_data={"species": "P", "energy_kev": 40.0},
        status=status_value,
    )
    JobStore.create_job(job)
    return job


def test_cancel_returns_200_when_broker_revoke_raises(client, monkeypatch):
    """A broker outage during revoke must NOT fail a successful cancel."""
    from app.celery_app import celery_app

    def _boom(*args, **kwargs):
        raise RuntimeError("broker unavailable (simulated)")

    monkeypatch.setattr(celery_app.control, "revoke", _boom)

    job = _seed_job(JobStatus.QUEUED)
    resp = client.post(f"/api/jobs/{job.id}/cancel", headers=_auth())

    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "cancelled"
    # The state change really happened, despite the broker error.
    assert JobStore.get_job(job.id).status == JobStatus.CANCELLED


def test_cancel_running_job_succeeds_despite_broker(client, monkeypatch):
    """Running jobs are cancellable too, broker still unavailable."""
    from app.celery_app import celery_app

    monkeypatch.setattr(
        celery_app.control,
        "revoke",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")),
    )

    job = _seed_job(JobStatus.RUNNING, job_id="job-cancel-running")
    resp = client.post(f"/api/jobs/{job.id}/cancel", headers=_auth())

    assert resp.status_code == 200, resp.text
    assert JobStore.get_job(job.id).status == JobStatus.CANCELLED


def test_cancel_completed_job_returns_400(client):
    """A terminal job cannot be cancelled (validation precedes the broker)."""
    job = _seed_job(JobStatus.COMPLETED, job_id="job-cancel-done")
    resp = client.post(f"/api/jobs/{job.id}/cancel", headers=_auth())
    assert resp.status_code == 400


def test_cancel_unknown_job_returns_404(client):
    resp = client.post("/api/jobs/no-such-job/cancel", headers=_auth())
    assert resp.status_code == 404


def test_cancel_requires_auth(client):
    resp = client.post("/api/jobs/whatever/cancel")
    assert resp.status_code in (401, 403)

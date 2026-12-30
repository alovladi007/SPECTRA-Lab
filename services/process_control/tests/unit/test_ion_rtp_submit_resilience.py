"""Unit tests: ion/RTP run submit + cancel must survive a Celery broker outage.

The standalone ion and RTP REST routers (`/api/ion/*`, `/api/rtp/*`) — which the
Ion Implantation and RTP dashboard pages call directly — commit the run to the
in-memory JobStore *before* signalling Celery. The Celery call (`apply_async` to
enqueue, `control.revoke` to cancel) is a best-effort side effect. Before the
fix in services/process_control/app/{routers/ion.py,routers/rtp.py} (via the
shared `app.celery_safe.best_effort`), a broker/transport failure turned a
*successful* submit/cancel into a user-facing 500, even though the run state had
already been committed.

Self-contained like test_jobs_cancel_resilience.py: the routers use the PC-local
token auth + in-memory JobStore and touch NO database, so we mount just those
routers on a throwaway app and avoid the shared SQLite test engine entirely.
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

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.auth import Role, create_access_token  # noqa: E402
from app.models.job import Job, JobStatus, JobStore, JobType  # noqa: E402
from app.routers.ion import router as ion_router  # noqa: E402
from app.routers.rtp import router as rtp_router  # noqa: E402

from services.process_control.tests.unit.account_directory import (  # noqa: E402
    ACTORS,
    ORGANIZATION,
    install_directory,
)

pytestmark = pytest.mark.unit

ORG_ID = ORGANIZATION

ION_BODY = {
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
}

RTP_BODY = {
    "segments": [
        {"target_temp_c": 800, "duration_s": 5, "ramp_rate_c_s": 50},
        {"target_temp_c": 1000, "duration_s": 10, "ramp_rate_c_s": 40},
        {"target_temp_c": 1000, "duration_s": 30},
        {"target_temp_c": 400, "duration_s": 15, "ramp_rate_c_s": 40},
    ],
    "initial_temp_c": 25.0,
    "n2_flow_slm": 10.0,
    "o2_flow_slm": 0.0,
    "controller_type": "pid",
    "pid_kp": 5.0,
    "pid_ki": 0.5,
    "pid_kd": 1.0,
    "wafer_id": "W12345",
    "lot_id": "LOT-001",
}


@pytest.fixture
def client(monkeypatch):
    # This router fixture never creates pc_jobs, even when a developer
    # has a database configured for the rest of the stack.
    monkeypatch.setenv("PC_JOBSTORE_BACKEND", "memory")
    app = FastAPI()
    engine = install_directory(app)
    app.include_router(ion_router)
    app.include_router(rtp_router)
    JobStore._jobs.clear()
    try:
        yield TestClient(app)
    finally:
        engine.dispose()
        JobStore._jobs.clear()


def _auth(role: Role = Role.ENGINEER) -> dict:
    token = create_access_token(
        user_id=ACTORS[role],
        email="submit@test.local",
        org_id=ORG_ID,
        role=role,
    )
    return {"Authorization": f"Bearer {token}"}


def _boom(*args, **kwargs):
    raise RuntimeError("broker unavailable (simulated)")


# --------------------------------------------------------------------------- #
# Submit (apply_async) resilience                                             #
# --------------------------------------------------------------------------- #


def test_create_ion_run_returns_201_when_apply_async_raises(client, monkeypatch):
    """A broker outage during enqueue must NOT fail a committed ion run."""
    from app.tasks.ion_tasks import execute_ion_run

    monkeypatch.setattr(execute_ion_run, "apply_async", _boom)

    resp = client.post("/api/ion/runs", json=ION_BODY, headers=_auth())

    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["status"] == "queued"
    # The run really was committed to the store, despite the broker error.
    assert JobStore.get_job(body["job_id"]) is not None


def test_create_rtp_run_returns_201_when_apply_async_raises(client, monkeypatch):
    """A broker outage during enqueue must NOT fail a committed RTP run."""
    from app.tasks.rtp_tasks import execute_rtp_run

    monkeypatch.setattr(execute_rtp_run, "apply_async", _boom)

    resp = client.post("/api/rtp/runs", json=RTP_BODY, headers=_auth())

    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["status"] == "queued"
    assert JobStore.get_job(body["job_id"]) is not None


def test_create_ion_run_still_succeeds_with_working_broker(client, monkeypatch):
    """Happy path: apply_async called once, run queued (no broker contact in test)."""
    from app.tasks.ion_tasks import execute_ion_run

    calls = []
    monkeypatch.setattr(execute_ion_run, "apply_async", lambda *a, **k: calls.append((a, k)))

    resp = client.post("/api/ion/runs", json=ION_BODY, headers=_auth())

    assert resp.status_code == 201, resp.text
    assert resp.json()["status"] == "queued"
    assert len(calls) == 1  # the enqueue was attempted exactly once


def test_create_ion_run_invalid_recipe_returns_400_before_broker(client, monkeypatch):
    """Recipe validation precedes the broker call: bad input is a 400, not swallowed."""
    from app.tasks.ion_tasks import execute_ion_run

    # If validation is reached past, this would blow up — proving 400 comes first.
    monkeypatch.setattr(execute_ion_run, "apply_async", _boom)

    bad = dict(ION_BODY, energy_kev=99999)  # exceeds the schema's le=200 bound
    resp = client.post("/api/ion/runs", json=bad, headers=_auth())

    assert resp.status_code in (400, 422), resp.text


def test_create_rtp_run_accepts_hold_segment(client, monkeypatch):
    """Regression: a hold segment (no ramp_rate_c_s → serialised as null) must
    validate cleanly. validate_rtp_recipe used to crash on `abs(None)`, 500-ing
    the RTP submit on its own documented example recipe."""
    from app.tasks.rtp_tasks import execute_rtp_run, validate_rtp_recipe

    # Direct validator check: the example body carries a hold segment.
    result = validate_rtp_recipe(RTP_BODY)
    assert result["valid"] is True, result["errors"]

    # And end-to-end through the endpoint (broker stubbed to a no-op).
    monkeypatch.setattr(execute_rtp_run, "apply_async", lambda *a, **k: None)
    resp = client.post("/api/rtp/runs", json=RTP_BODY, headers=_auth())
    assert resp.status_code == 201, resp.text


# --------------------------------------------------------------------------- #
# Cancel (control.revoke) resilience — standalone ion/rtp routers             #
# --------------------------------------------------------------------------- #


def _seed_job(run_id: str, job_type: JobType, job_id: str) -> Job:
    job = Job(
        id=job_id,
        run_id=run_id,
        org_id=ORG_ID,
        job_type=job_type,
        user_id=ACTORS[Role.ENGINEER],
        recipe_data={"species": "P", "energy_kev": 40.0},
        status=JobStatus.QUEUED,
    )
    JobStore.create_job(job)
    return job


def test_cancel_ion_run_returns_200_when_revoke_raises(client, monkeypatch):
    from app.celery_app import celery_app

    monkeypatch.setattr(celery_app.control, "revoke", _boom)
    _seed_job("ION-CANCEL-1", JobType.ION_IMPLANT, "job-ion-cancel-1")

    resp = client.delete("/api/ion/runs/ION-CANCEL-1", headers=_auth())

    assert resp.status_code == 200, resp.text
    assert JobStore.get_job("job-ion-cancel-1").status == JobStatus.CANCELLED


def test_cancel_rtp_run_returns_200_when_revoke_raises(client, monkeypatch):
    from app.celery_app import celery_app

    monkeypatch.setattr(celery_app.control, "revoke", _boom)
    _seed_job("RTP-CANCEL-1", JobType.RTP, "job-rtp-cancel-1")

    resp = client.delete("/api/rtp/runs/RTP-CANCEL-1", headers=_auth())

    assert resp.status_code == 200, resp.text
    assert JobStore.get_job("job-rtp-cancel-1").status == JobStatus.CANCELLED

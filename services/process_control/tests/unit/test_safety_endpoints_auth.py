"""Unit tests: the safety/calibration/audit surface must be locked down.

services/process_control/app/api/safety_endpoints.py previously had ZERO auth —
anyone who could reach :8003 could approve safety requests, write calibration
records, and forge audit entries. Phase 0.1 of the production-completion plan
added router-level authentication plus role guards on the write/approve
endpoints (engineer+ to create/request/e-sign, admin to approve).

Self-contained like test_ion_rtp_submit_resilience.py: the router uses the
PC-local token auth and module-level in-memory stores — no database — so we
mount just this router on a throwaway app.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from uuid import uuid4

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

from app.api.safety_endpoints import safety_router  # noqa: E402
from app.auth import Role, create_access_token  # noqa: E402
from app.safety import _calibration_records, _safety_approvals  # noqa: E402

from services.process_control.tests.unit.account_directory import (  # noqa: E402
    ACTORS,
    ORGANIZATION,
    install_directory,
)

pytestmark = pytest.mark.unit

ORG_ID = ORGANIZATION

CAL_BODY = {
    "instrument_id": str(uuid4()),
    "instrument_type": "pyrometer",
    "instrument_name": "Pyrometer #1",
    "calibrated_by": "Metrology Lab",
    "certificate_number": "CERT-001",
    "uncertainty_pct": 0.05,
    "standard_used": "NIST-traceable",
    "validity_days": 365,
}


@pytest.fixture
def client():
    app = FastAPI()
    engine = install_directory(app)
    app.include_router(safety_router)
    _calibration_records.clear()
    _safety_approvals.clear()
    try:
        yield TestClient(app)
    finally:
        engine.dispose()
        _calibration_records.clear()
        _safety_approvals.clear()


def _auth(role: Role) -> dict:
    token = create_access_token(
        user_id=ACTORS[role],
        email=f"{role.value}@test.local",
        org_id=ORG_ID,
        role=role,
    )
    return {"Authorization": f"Bearer {token}"}


# --------------------------------------------------------------------------- #
# Authentication: everything requires a token                                  #
# --------------------------------------------------------------------------- #


def test_reads_require_auth(client):
    for path in (
        "/api/v1/safety/calibration/records",
        "/api/v1/safety/approvals",
        "/api/v1/safety/audit/records",
        "/api/v1/safety/compliance/summary",
    ):
        resp = client.get(path)
        assert resp.status_code in (401, 403), f"{path} -> {resp.status_code}"


def test_writes_require_auth(client):
    resp = client.post("/api/v1/safety/calibration/records", json=CAL_BODY)
    assert resp.status_code in (401, 403)
    resp = client.post(f"/api/v1/safety/approvals/{uuid4()}/approve", json={})
    assert resp.status_code in (401, 403)


def test_reads_work_with_any_authenticated_role(client):
    resp = client.get("/api/v1/safety/calibration/records", headers=_auth(Role.VIEWER))
    assert resp.status_code == 200, resp.text
    assert resp.json() == []


# --------------------------------------------------------------------------- #
# RBAC: viewers cannot mutate; approval authority is admin-only                #
# --------------------------------------------------------------------------- #


def test_viewer_cannot_create_calibration(client):
    resp = client.post(
        "/api/v1/safety/calibration/records", json=CAL_BODY, headers=_auth(Role.VIEWER)
    )
    assert resp.status_code == 403, resp.text


def test_engineer_can_create_calibration(client):
    resp = client.post(
        "/api/v1/safety/calibration/records", json=CAL_BODY, headers=_auth(Role.ENGINEER)
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["instrument_name"] == "Pyrometer #1"


def test_engineer_cannot_approve_admin_can(client):
    # Engineer submits an approval request...
    req = client.post(
        "/api/v1/safety/approvals/request",
        json={
            "run_id": str(uuid4()),
            "process_type": "ion_implant",
            "hazard_level": "HIGH",
            "requested_by": "engineer@test.local",
            "hazards": ["high-dose implant"],
            "mitigations": ["interlocks verified"],
        },
        headers=_auth(Role.ENGINEER),
    )
    assert req.status_code == 200, req.text
    approval_id = req.json()["id"]

    decision = {"approver": "admin@test.local", "approved": True, "reason": "ok"}

    # ...an engineer must NOT be able to approve it...
    resp = client.post(
        f"/api/v1/safety/approvals/{approval_id}/approve",
        json=decision,
        headers=_auth(Role.ENGINEER),
    )
    assert resp.status_code == 403, resp.text

    # ...but an admin can.
    resp = client.post(
        f"/api/v1/safety/approvals/{approval_id}/approve",
        json=decision,
        headers=_auth(Role.ADMIN),
    )
    assert resp.status_code == 200, resp.text

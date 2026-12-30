"""Pytest fixtures for process_control integration tests.

Two auth systems are at play in this service:

  1. **Shared auth** (services/shared/db/deps.py + services/shared/auth/jwt.py)
     is what the SPC and VM endpoints (api/endpoints.py, written in
     Session 2.2) use. They take a SQL `User` from `db_session` and a
     bearer token minted by services/shared. Re-uses the LIMS test
     pattern from services/lims/tests/conftest.py.

  2. **PC-local auth** (services/process_control/app/auth.py) is what
     the modern routers (app/routers/{ion,rtp,jobs,websocket}.py) use.
     It validates JWTs against `JWT_SECRET_KEY` (env), accepts a
     Pydantic `User` model with explicit `permissions: List[Permission]`
     — no DB lookup. Tests mint these tokens directly via
     `app.auth.create_access_token()`.

This conftest exposes fixtures for BOTH so the tests can pick the right
one per endpoint:

  - shared_engineer_token / shared_pi_token / shared_admin_token —
    JWTs from the shared auth system (SPC + VM endpoints).
  - pc_engineer_token / pc_admin_token — JWTs from the PC auth system
    (Ion + RTP + Jobs endpoints).

Authored in Session 2.2b.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Generator

# ----------------------------------------------------------------------------
# sys.path bootstrap — process_control uses `from app.X` imports because
# its Dockerfile sets WORKDIR=/app. Tests run from the repo root, so we
# need services/process_control on sys.path before any `from app.X`
# import (including via the FastAPI app under test).
# ----------------------------------------------------------------------------

_PC_ROOT = Path(__file__).resolve().parents[2]  # services/process_control/
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

# SIMULATION_MODE must be true for tests so startup_hardware doesn't try
# to import production drivers. The other env vars below match what
# services/process_control/app/auth.py reads at import time.
os.environ.setdefault("SIMULATION_MODE", "true")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-pc-integration-tests")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

# Re-export shared fixtures (db_engine, db_session, org1, users, tokens).
# This is the same pattern services/lims/tests/conftest.py uses.
from services.shared.tests.conftest import (  # noqa: F401
    db_engine,
    db_session,
    org1,
    org2,
    admin_user,
    pi_user,
    engineer_user,
    technician_user,
    viewer_user,
    org2_engineer,
    admin_token as shared_admin_token,
    pi_token as shared_pi_token,
    engineer_token as shared_engineer_token,
    technician_token as shared_technician_token,
    viewer_token as shared_viewer_token,
)

from services.shared.db.deps import get_db

# ----------------------------------------------------------------------------
# FastAPI app + TestClient
# ----------------------------------------------------------------------------


@pytest.fixture
def pc_client(db_session: Session) -> Generator[TestClient, None, None]:
    """TestClient bound to the process_control FastAPI app, with get_db
    overridden to use the in-memory test session. JobStore is cleared
    between tests so run lifecycle tests start clean."""

    # Import app inside the fixture so the sys.path bootstrap above has
    # already taken effect before `from app.main import app` runs.
    from app.main import app
    from app.models.job import JobStore

    JobStore._jobs.clear()

    def _override_get_db():
        try:
            yield db_session
        finally:
            pass  # session lifecycle owned by db_session fixture

    app.dependency_overrides[get_db] = _override_get_db
    # JobStore deliberately owns its own sessions (job state must survive
    # request rollbacks) and ignores the get_db override — point it at the
    # SQLite fixture engine, otherwise it writes to the real DATABASE_URL
    # Postgres where the fixture org doesn't exist (audit-FK violation on a
    # fresh CI database). Phase 4.1.
    from sqlalchemy.orm import sessionmaker as _sessionmaker

    JobStore.configure(session_factory=_sessionmaker(bind=db_session.get_bind()))
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
        JobStore.configure(session_factory=None)
        JobStore._jobs.clear()


# ----------------------------------------------------------------------------
# Auth header helpers
# ----------------------------------------------------------------------------


def _bearer(token: str | dict) -> dict:
    """Return Authorization header for either a raw string or a token-pair dict."""
    if isinstance(token, dict):
        token = token["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def shared_auth_header():
    """Build a Bearer header from a shared-auth token-pair dict."""
    return _bearer


# ----------------------------------------------------------------------------
# PC-local auth tokens
# ----------------------------------------------------------------------------
# These mint tokens with the process_control service's own
# `create_access_token` so the modern ion/rtp/jobs routers' RBAC
# checks pass. The org_id is taken from the shared `org1` fixture so
# the same Organization row backs both auth systems in a given test.


@pytest.fixture
def pc_admin_token(org1, admin_user) -> str:
    from app.auth import Role, create_access_token

    return create_access_token(
        user_id=str(admin_user.id),
        email=admin_user.email,
        org_id=str(org1.id),
        role=Role.ADMIN,
    )


@pytest.fixture
def pc_engineer_token(org1, engineer_user) -> str:
    from app.auth import Role, create_access_token

    return create_access_token(
        user_id=str(engineer_user.id),
        email=engineer_user.email,
        org_id=str(org1.id),
        role=Role.ENGINEER,
    )


@pytest.fixture
def pc_operator_token(org1, technician_user) -> str:
    from app.auth import Role, create_access_token

    return create_access_token(
        user_id=str(technician_user.id),
        email=technician_user.email,
        org_id=str(org1.id),
        role=Role.OPERATOR,
    )


@pytest.fixture
def pc_viewer_token(org1, viewer_user) -> str:
    from app.auth import Role, create_access_token

    return create_access_token(
        user_id=str(viewer_user.id),
        email=viewer_user.email,
        org_id=str(org1.id),
        role=Role.VIEWER,
    )


@pytest.fixture
def pc_auth_header():
    """Build an Authorization header from a PC-local token string."""
    return _bearer

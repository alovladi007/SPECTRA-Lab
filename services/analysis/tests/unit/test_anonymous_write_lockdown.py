"""Anonymous-access lockdown regression tests.

The CMP analytics router (app/modules/cmp/routers.py) and the FAIR export
router (app/api/v1/fair_routes.py) used to be mounted with no auth gate at
all. They are now gated router-wide with ``Depends(get_current_user)`` (the
same pattern as the sibling PVD router), with one deliberate exception:
``GET /api/cmp/health`` stays public because the frontend polls it without
credentials — it lives on a separate, un-gated ``health_router``.

Strategy mirrors test_electrical_router.py: a throwaway FastAPI app with the
routers mounted, exercised over TestClient with NO Authorization header.
``get_current_user`` rejects anonymous requests before running any query, so
no dependency override or live database is needed — but its ``get_db``
sub-dependency still instantiates a session factory, which requires a
resolvable DATABASE_URL, so we default one (never connected to) below.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
if str(_ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_ROOT))

# The session factory behind `get_db` needs a URL to build an engine, even
# though these tests never touch the database (401 fires first). A real
# DATABASE_URL from the environment wins; sqlite is the hermetic fallback.
os.environ.setdefault("DATABASE_URL", "sqlite://")

from app.api.v1.fair_routes import router as fair_router  # noqa: E402
from app.modules.cmp.routers import health_router as cmp_health_router  # noqa: E402
from app.modules.cmp.routers import router as cmp_router  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.api]


@pytest.fixture()
def client() -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(cmp_router)
    app.include_router(cmp_health_router)
    app.include_router(fair_router)
    with TestClient(app) as c:
        yield c


def test_cmp_ingest_run_logs_rejects_anonymous(client: TestClient):
    """A valid write payload with no Authorization header must be rejected
    by the router-level auth gate (401 from get_current_user; 403 tolerated
    in case the security scheme is ever switched to auto_error=True)."""
    response = client.post("/api/cmp/ingest/run-logs", json={"file_path": "/tmp/runs.csv"})
    assert response.status_code in (401, 403), response.text


def test_cmp_health_stays_public(client: TestClient):
    """GET /api/cmp/health is polled unauthenticated by the frontend — it
    must remain public, with the exact pre-lockdown path and shape."""
    response = client.get("/api/cmp/health")
    assert response.status_code == 200, response.text
    assert response.json() == {"status": "healthy", "module": "cmp"}


def test_fair_export_rejects_anonymous(client: TestClient):
    """POST /api/v1/fair/export with no Authorization header → 401/403."""
    response = client.post(
        "/api/v1/fair/export",
        json={
            "title": "Anonymous probe",
            "description": "should never be exported",
            "creators": ["Nobody"],
        },
    )
    assert response.status_code in (401, 403), response.text

"""Auth-gating tests for the diffusion and oxidation routers.

Strategy: throwaway FastAPI app with only the diffusion + oxidation
routers mounted (same TestClient pattern as test_electrical_router.py).
No dependency overrides — the point is precisely that an unauthenticated
request must be rejected by `get_current_user` (401 "Not authenticated")
before any handler or database code runs, instead of anonymously
returning every org's rows as these routers did before the lockdown.

The websocket auth (`?token=` JWT, close 1008 on failure) is exercised
by live checks rather than unit tests.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
if str(_ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_ROOT))

# Repo root so `services.shared.*` imports resolve when pytest is invoked
# from somewhere other than the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.routers.diffusion import health_router as diffusion_health_router  # noqa: E402
from app.routers.diffusion import router as diffusion_router  # noqa: E402
from app.routers.oxidation import health_router as oxidation_health_router  # noqa: E402
from app.routers.oxidation import router as oxidation_router  # noqa: E402

from services.shared.db.deps import get_db  # noqa: E402


def _stub_db() -> Iterator[None]:
    """get_db override: the real one needs DATABASE_URL, but none of these
    tests may reach the database — `get_current_user` must 401 first."""
    yield None


@pytest.fixture()
def client() -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(diffusion_router)
    app.include_router(diffusion_health_router)
    app.include_router(oxidation_router)
    app.include_router(oxidation_health_router)
    # Only the DB dependency is overridden — get_current_user stays REAL so
    # the anonymous-rejection path is what's actually exercised.
    app.dependency_overrides[get_db] = _stub_db
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Unauthenticated requests are rejected
# ---------------------------------------------------------------------------


def test_diffusion_list_furnaces_requires_auth(client: TestClient):
    """GET /api/v1/diffusion/furnaces with no token -> 401/403."""
    response = client.get("/api/v1/diffusion/furnaces")
    assert response.status_code in (401, 403), response.text


def test_oxidation_list_furnaces_requires_auth(client: TestClient):
    """GET /api/v1/oxidation/furnaces with no token -> 401/403."""
    response = client.get("/api/v1/oxidation/furnaces")
    assert response.status_code in (401, 403), response.text


def test_diffusion_create_furnace_requires_auth(client: TestClient):
    """POST /api/v1/diffusion/furnaces with no token -> 401/403.

    The auth dependency must reject the request before body validation,
    so an empty JSON body must yield 401/403 — not 422.
    """
    response = client.post("/api/v1/diffusion/furnaces", json={})
    assert response.status_code in (401, 403), response.text


# ---------------------------------------------------------------------------
# The health probes stay public (separate un-gated routers)
# ---------------------------------------------------------------------------


def test_health_endpoints_stay_public(client: TestClient):
    for path in ("/api/v1/diffusion/health", "/api/v1/oxidation/health"):
        response = client.get(path)
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "healthy"

"""Auth-gating tests for the anonymous compute routers (Phase 0.2 lockdown).

The electrical, optical, structural, simulation, and ML (AutoML / A/B
testing / explainability / monitoring) routers used to be mounted with no
auth gate at all — anyone who could reach the service could run compute.
They are now gated router-wide with ``Depends(get_current_user)`` (the same
pattern as the CMP/PVD/diffusion/oxidation routers), with deliberate
exceptions: the optical, structural, simulation, and monitoring health
probes stay public on separate un-gated ``health_router``s.

Strategy mirrors test_anonymous_write_lockdown.py: a throwaway FastAPI app
with the routers mounted exactly as app/main.py mounts them, exercised over
TestClient with NO Authorization header. ``get_current_user`` rejects
anonymous requests before running any handler code, so no dependency
override or live database is needed — but its ``get_db`` sub-dependency
still instantiates a session factory, which requires a resolvable
DATABASE_URL, so we default one (never connected to) below.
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

# Repo root so `services.shared.*` imports resolve when pytest is invoked
# from somewhere other than the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# The session factory behind `get_db` needs a URL to build an engine, even
# though these tests never touch the database (401 fires first). A real
# DATABASE_URL from the environment wins; sqlite is the hermetic fallback.
os.environ.setdefault("DATABASE_URL", "sqlite://")

from app.api.v1.ml.ab_testing import router as ab_testing_router  # noqa: E402
from app.api.v1.ml.automl import router as automl_router  # noqa: E402
from app.api.v1.ml.explainability import router as explainability_router  # noqa: E402
from app.api.v1.ml.monitoring import health_router as monitoring_health_router  # noqa: E402
from app.api.v1.ml.monitoring import router as monitoring_router  # noqa: E402
from app.api.v1.optical import health_router as optical_health_router  # noqa: E402
from app.api.v1.optical import router as optical_router  # noqa: E402
from app.api.v1.simulation import simulation_health_router  # noqa: E402
from app.api.v1.simulation import simulation_router  # noqa: E402
from app.api.v1.structural import health_router as structural_health_router  # noqa: E402
from app.api.v1.structural import router as structural_router  # noqa: E402
from app.routers.electrical import router as electrical_router  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.api]


@pytest.fixture()
def client() -> Iterator[TestClient]:
    """Throwaway app with the compute routers mounted as in app/main.py."""
    app = FastAPI()
    # ML + simulation routers gain their /api/v1 prefix at include time.
    app.include_router(automl_router, prefix="/api/v1")
    app.include_router(explainability_router, prefix="/api/v1")
    app.include_router(ab_testing_router, prefix="/api/v1")
    app.include_router(monitoring_router, prefix="/api/v1")
    app.include_router(monitoring_health_router, prefix="/api/v1")
    app.include_router(simulation_router, prefix="/api/v1")
    app.include_router(simulation_health_router, prefix="/api/v1")
    # These carry their full prefix themselves.
    app.include_router(optical_router)
    app.include_router(optical_health_router)
    app.include_router(structural_router)
    app.include_router(structural_health_router)
    app.include_router(electrical_router)
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Unauthenticated requests are rejected (401 from get_current_user; 403
# tolerated in case the security scheme is ever switched to auto_error=True).
# The gate must fire BEFORE body validation, so valid-shaped payloads are
# not even required — but we send plausible ones to prove real calls die.
# ---------------------------------------------------------------------------


def test_electrical_analyze_rejects_anonymous(client: TestClient):
    """POST /api/v1/electrical/four-point-probe/analyze with no token."""
    response = client.post(
        "/api/v1/electrical/four-point-probe/analyze",
        json={"current_a": 1e-3, "voltage_v": 0.01},
    )
    assert response.status_code in (401, 403), response.text


def test_optical_analyze_rejects_anonymous(client: TestClient):
    """POST /api/v1/optical/uv-vis/analyze with no token."""
    response = client.post(
        "/api/v1/optical/uv-vis/analyze",
        json={"wavelength_nm": [400.0, 500.0, 600.0], "signal": [0.9, 0.8, 0.7]},
    )
    assert response.status_code in (401, 403), response.text


def test_structural_analyze_rejects_anonymous(client: TestClient):
    """POST /api/v1/structural/xrd/analyze with no token."""
    response = client.post(
        "/api/v1/structural/xrd/analyze",
        json={"two_theta": [20.0, 30.0, 40.0], "intensity": [10.0, 100.0, 20.0]},
    )
    assert response.status_code in (401, 403), response.text


def test_simulation_run_rejects_anonymous(client: TestClient):
    """POST /api/v1/simulation/oxidation with no token."""
    response = client.post(
        "/api/v1/simulation/oxidation",
        json={"temperature": 1000.0, "time": 60.0, "ambient": "dry", "pressure": 1.0},
    )
    assert response.status_code in (401, 403), response.text


def test_automl_run_pipeline_rejects_anonymous(client: TestClient):
    """POST /api/v1/automl/run-pipeline with no token."""
    response = client.post("/api/v1/automl/run-pipeline", json={})
    assert response.status_code in (401, 403), response.text


def test_ab_testing_tournament_rejects_anonymous(client: TestClient):
    """POST /api/v1/ab-testing/tournament with no token."""
    response = client.post("/api/v1/ab-testing/tournament", json={})
    assert response.status_code in (401, 403), response.text


def test_explainability_available_models_rejects_anonymous(client: TestClient):
    """GET /api/v1/explainability/available-models with no token.

    The vm-models page reaches this through fetchAPI, which attaches the
    bearer token — anonymous access has no legitimate caller.
    """
    response = client.get("/api/v1/explainability/available-models")
    assert response.status_code in (401, 403), response.text


def test_monitoring_detect_rejects_anonymous(client: TestClient):
    """POST /api/v1/monitoring/anomaly-detection/detect with no token."""
    response = client.post("/api/v1/monitoring/anomaly-detection/detect", json={})
    assert response.status_code in (401, 403), response.text


# ---------------------------------------------------------------------------
# The health probes stay public (separate un-gated routers)
# ---------------------------------------------------------------------------


def test_optical_health_stays_public(client: TestClient):
    response = client.get("/api/v1/optical/health")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "healthy"


def test_structural_health_stays_public(client: TestClient):
    response = client.get("/api/v1/structural/health")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "healthy"


def test_simulation_health_stays_public(client: TestClient):
    response = client.get("/api/v1/simulation/health")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "healthy"


def test_monitoring_health_stays_public(client: TestClient):
    response = client.get("/api/v1/monitoring/health")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "healthy"

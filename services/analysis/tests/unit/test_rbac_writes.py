"""Role-guard (RBAC) tests for analysis-service write endpoints (Phase 0.2).

Authentication alone is not enough: a VIEWER holds a valid JWT but must
not be able to mutate org data. Every POST/PUT/PATCH/DELETE on the
diffusion, oxidation, CMP, PVD, CVD, and predictive-maintenance routers
is now gated with ``require_engineer_or_above``, and these tests pin
that contract:

  - viewer  -> 403 on writes (the RoleGuard fires before any handler or
    body validation runs),
  - engineer -> anything BUT 401/403 (typically 422 for the probe bodies
    used here, or 500 where a handler reaches the stubbed-out DB — the
    point is only that the role guard does not reject engineers).

Strategy mirrors test_diffusion_oxidation_auth.py: a throwaway FastAPI
app with the routers mounted and ``get_db`` stubbed. Unlike that module,
``get_current_user`` IS overridden here — with a real User ORM instance
carrying the role under test — because what's exercised is the RoleGuard
layered on top of authentication (``require_engineer_or_above`` resolves
its ``get_current_user`` sub-dependency through the override).

NOTE on the double override: the diffusion/oxidation/CMP/PVD routers
import the deps via ``services.shared.db.deps``, while the CVD and
predictive-maintenance routers import the same file as the top-level
``db.deps`` module (they sys.path-insert services/shared). Python caches
modules by name, so those are two distinct module objects with distinct
function identities — both must be overridden for the override to reach
every router.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator
from uuid import uuid4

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

# services/shared as a top-level root, so `db.deps` resolves to the same
# module instance the CVD / predictive-maintenance routers import.
_SHARED_ROOT = _REPO_ROOT / "services" / "shared"
if str(_SHARED_ROOT) not in sys.path:
    sys.path.insert(0, str(_SHARED_ROOT))

# The session factory behind `get_db` needs a URL to build an engine, even
# though these tests never touch the database (get_db is overridden).
os.environ.setdefault("DATABASE_URL", "sqlite://")

import db.deps as legacy_deps  # noqa: E402  (the `db.deps` module instance)

from app.modules.cmp.routers import router as cmp_router  # noqa: E402
from app.modules.pvd.routers import router as pvd_router  # noqa: E402
from app.routers.cvd import router as cvd_router  # noqa: E402
from app.routers.diffusion import router as diffusion_router  # noqa: E402
from app.routers.oxidation import router as oxidation_router  # noqa: E402
from app.routers.predictive_maintenance import router as pdm_router  # noqa: E402

import services.shared.db.deps as shared_deps  # noqa: E402
from services.shared.db.models import User, UserRole  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.api]


def _stub_db() -> Iterator[None]:
    """get_db override: none of the viewer tests may reach the database —
    the RoleGuard must 403 first. Engineer probes that do reach a handler
    fail loudly on the None session (asserted as 'not 401/403')."""
    yield None


def _fake_user(role: UserRole) -> User:
    """A real (non-persisted) User ORM instance with the role under test.

    ``require_engineer_or_above`` inspects ``current_user.role.value`` (and
    logs ``.email`` on rejection), so the genuine model is the honest stub.
    """
    return User(
        id=uuid4(),
        organization_id=uuid4(),
        email=f"{role.value}@rbac-test.local",
        name=f"RBAC {role.value}",
        role=role,
        password_hash="not-a-real-hash",
        is_active=True,
    )


def _build_client(user: User) -> TestClient:
    app = FastAPI()
    app.include_router(diffusion_router)
    app.include_router(oxidation_router)
    app.include_router(cmp_router)
    app.include_router(pvd_router)
    app.include_router(cvd_router)
    app.include_router(pdm_router)
    # Override BOTH module instances of the deps (see module docstring).
    for deps_module in (shared_deps, legacy_deps):
        app.dependency_overrides[deps_module.get_current_user] = lambda: user
        app.dependency_overrides[deps_module.get_db] = _stub_db
        # Phase 2.2: routers moved onto get_tenant_db (RLS GUC sessions);
        # stub it identically or handlers open a REAL engine in CI.
        app.dependency_overrides[deps_module.get_tenant_db] = _stub_db
    # 500s from handlers hitting the stubbed DB must come back as responses,
    # not blow up the test process — engineers assert on the status code.
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def viewer_client() -> Iterator[TestClient]:
    with _build_client(_fake_user(UserRole.VIEWER)) as client:
        yield client


@pytest.fixture()
def engineer_client() -> Iterator[TestClient]:
    with _build_client(_fake_user(UserRole.ENGINEER)) as client:
        yield client


# Every case is (method, path, json_body). Bodies are minimal probes: for
# viewers the guard must fire before body validation (403, never 422); for
# engineers anything except 401/403 proves the guard admits them.
WRITE_CASES = [
    ("post", "/api/v1/diffusion/furnaces", {}),
    ("post", "/api/v1/oxidation/furnaces", {}),
    # CMP: router-level auth + per-endpoint role guard (one ingest probe).
    ("post", "/api/cmp/ingest/run-logs", {"file_path": "/tmp/rbac-probe.csv"}),
    # PVD: role guard in the route's dependencies=[...] list.
    (
        "post",
        "/api/pvd/spc/config",
        {"tool_id": 1, "chamber_id": 2, "metric_name": "thickness_nm"},
    ),
    # CVD: the five formerly-unguarded ingestion writes + the analytics POST.
    ("post", "/api/v1/cvd/telemetry", {}),
    ("post", "/api/v1/cvd/telemetry/bulk", {}),
    ("post", "/api/v1/cvd/results", {}),
    ("post", "/api/v1/cvd/spc/series", {}),
    ("post", "/api/v1/cvd/spc/points", {}),
    ("post", "/api/v1/cvd/analytics", {}),
    # Predictive maintenance: the two formerly-unguarded writes.
    ("post", "/api/v1/predictive-maintenance/events", {}),
    (
        "patch",
        f"/api/v1/predictive-maintenance/health/{uuid4()}",
        {},
    ),
]

_CASE_IDS = [f"{method.upper()} {path}" for method, path, _ in WRITE_CASES]


@pytest.mark.parametrize(("method", "path", "body"), WRITE_CASES, ids=_CASE_IDS)
def test_viewer_cannot_write(viewer_client: TestClient, method: str, path: str, body: dict):
    """An authenticated VIEWER gets 403 on every write endpoint."""
    response = getattr(viewer_client, method)(path, json=body)
    assert response.status_code == 403, (
        f"{method.upper()} {path} must 403 for a viewer, got "
        f"{response.status_code}: {response.text}"
    )


@pytest.mark.parametrize(("method", "path", "body"), WRITE_CASES, ids=_CASE_IDS)
def test_engineer_not_role_blocked(engineer_client: TestClient, method: str, path: str, body: dict):
    """An ENGINEER passes the role guard: never 401/403 (422/500 from the
    probe body or the stubbed DB are expected and fine)."""
    response = getattr(engineer_client, method)(path, json=body)
    assert response.status_code not in (401, 403), (
        f"{method.upper()} {path} must not be role-blocked for an engineer, got "
        f"{response.status_code}: {response.text}"
    )


def test_viewer_can_still_read(viewer_client: TestClient):
    """Reads stay role-free: a viewer GET must not be rejected by the role
    guard (the stubbed DB may 500 — the assertion is only 'not 401/403')."""
    response = viewer_client.get("/api/v1/diffusion/furnaces")
    assert response.status_code not in (401, 403), response.text

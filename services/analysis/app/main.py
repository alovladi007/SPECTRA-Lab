"""
Analysis Service - Port 8001
"""

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging
import os
import sys
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# Add services/shared to path for `from db.base import Base` style imports
# used across the rest of the analysis service. The full sys.path-hack
# sweep is scoped for a follow-up session per docs/BUILD_PLAN.md.
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "shared"))

# Add repo root to path so `services.shared.*` imports resolve
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

# Import ML routers (monitoring's un-gated health probe rides a separate
# router, mirroring the diffusion/oxidation/cmp split).
from app.api.v1 import (
    automl_router,
    explainability_router,
    ab_testing_router,
    monitoring_router,
    monitoring_health_router,
)
from app.api.v1.simulation import simulation_health_router, simulation_router

# Import runs and calibrations routers
from app.api import runs_router, calibrations_router, results_router

# Import CVD router
from app.routers.cvd import router as cvd_router
from app.routers.cvd_overview import router as cvd_overview_router

# Import Diffusion router (+ un-gated health probe router)
from app.routers.diffusion import health_router as diffusion_health_router
from app.routers.diffusion import router as diffusion_router

# Import Oxidation router (+ un-gated health probe router)
from app.routers.oxidation import health_router as oxidation_health_router
from app.routers.oxidation import router as oxidation_router

# Import SPC router (centralized Statistical Process Control)
from app.routers.spc import router as spc_router

# Import Calibration router
from app.routers.calibration import router as calibration_router

# Import Predictive Maintenance router
from app.routers.predictive_maintenance import router as predictive_maintenance_router

# Import PVD router (Physical Vapor Deposition)
from app.modules.pvd.routers import router as pvd_router

# Import CMP router (Chemical Mechanical Planarization). The main router is
# auth-gated router-wide; the health router stays public for frontend polling.
from app.modules.cmp.routers import health_router as cmp_health_router
from app.modules.cmp.routers import router as cmp_router

# Import STDF router (fab production-test-data ingestion)
from app.routers.stdf import router as stdf_router

# Import Electrical router (BJT / MOSFET / etc — Gummel + output curves)
from app.routers.electrical import router as electrical_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Verify database reachability at startup.

    This used to call Base.metadata.create_all(), which silently bypassed
    Alembic and caused schema drift. Schema is now owned exclusively by
    Alembic migrations (run via the migrate-session17 Makefile target or
    the deployment init container described in Phase 3 of BUILD_PLAN.md).

    A missing relational database makes /ready fail while /health stays
    available. An explicitly required immutable research index must be
    fully verified before the service starts.
    """
    from app.research.materials import preflight

    required = await asyncio.to_thread(preflight)
    if required:
        logger.info("Verified required materials indexes %s", ", ".join(required))
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        logger.warning(
            "DATABASE_URL not set; service starting in degraded mode. "
            "Set DATABASE_URL=postgresql+psycopg://spectra:spectra@localhost:5435/spectra "
            "for local development."
        )
    else:
        try:
            engine = create_engine(database_url, pool_pre_ping=True)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Database reachable at %s", _redact_url(database_url))
            engine.dispose()
        except SQLAlchemyError as exc:
            logger.warning(
                "Database not reachable at startup (%s); service will start "
                "in degraded mode and health checks will fail until DB is up.",
                exc.__class__.__name__,
            )
    yield


def _redact_url(url: str) -> str:
    """Return URL with credentials masked for safe logging."""
    if "@" not in url or "//" not in url:
        return url
    scheme, rest = url.split("//", 1)
    creds, host = rest.split("@", 1)
    return f"{scheme}//***@{host}"


from slowapi.errors import RateLimitExceeded  # noqa: E402
from starlette.middleware.sessions import SessionMiddleware  # noqa: E402

from services.shared.middleware import (  # noqa: E402
    RequestIDMiddleware,
    build_cors_allowlist,
    configure_logging,
    limiter,
    rate_limit_exception_handler,
)
from services.shared.observability import setup_metrics, setup_tracing  # noqa: E402

# structlog setup — Session 4.2
configure_logging(service_name="analysis")

app = FastAPI(
    title="SPECTRA-Lab Analysis API",
    version="1.0.0",
    description="Analysis and ML services for SPECTRA-Lab platform",
    lifespan=lifespan,
)

# Rate limiting + request-ID + sessions + CORS (all Session 4.2 / 4.1).
# Order matters — RequestIDMiddleware OUTERMOST so the contextvar binds
# before sessions, CORS, or handlers run.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exception_handler)
app.add_middleware(RequestIDMiddleware)

from services.shared.config import require_secret  # noqa: E402

app.add_middleware(
    SessionMiddleware,
    secret_key=require_secret("JWT_SECRET"),  # 4.4: rejects placeholders in prod
    same_site="lax",
    https_only=os.getenv("ENVIRONMENT", "development") == "production",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=build_cors_allowlist(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OIDC auth routes (Session 4.1). /auth/login, /auth/callback,
# /auth/logout, /auth/status. Mounted before everything else so the
# unauthenticated SSO dance never collides with API path prefixes.
from services.shared.auth.oidc_routes import oidc_router  # noqa: E402

app.include_router(oidc_router)

# Register ML routers (auth-gated router-wide). The un-gated health router
# keeps GET /api/v1/monitoring/health public while everything else
# requires auth.
app.include_router(automl_router, prefix="/api/v1")
app.include_router(explainability_router, prefix="/api/v1")
app.include_router(ab_testing_router, prefix="/api/v1")
app.include_router(monitoring_router, prefix="/api/v1")
app.include_router(monitoring_health_router, prefix="/api/v1")

# Register simulation routers (auth-gated router-wide). The un-gated health
# router keeps GET /api/v1/simulation/health public while everything else
# requires auth.
app.include_router(simulation_router, prefix="/api/v1")
app.include_router(simulation_health_router, prefix="/api/v1")

# Register runs and calibrations routers
app.include_router(runs_router)
app.include_router(calibrations_router)
app.include_router(results_router)

# FAIR data export (JSON-LD / RO-Crate / DataCite) — /api/v1/fair/*
from app.api.v1.fair_routes import router as fair_router

app.include_router(fair_router)

from app.research.router import router as research_router

app.include_router(research_router)

# Chemical analysis methods (XPS/XRF surface + SIMS/RBS/NAA/etch bulk). These
# were authored as standalone FastAPI apps that were never mounted, so the
# frontend's /api/{sims,rbs,naa,etch,xps,xrf,simulator}/* calls all 404'd.
# Graft their routers onto the main app so they serve natively on :8001.
from app.methods.chemical.bulk_analysis import app as _bulk_chem_app
from app.methods.chemical.surface_analysis import app as _surface_chem_app

app.include_router(_bulk_chem_app.router)
app.include_router(_surface_chem_app.router)

# Optical spectroscopy (UV-Vis-NIR / FTIR / Raman) — real DSP,
# /api/v1/optical/*. Auth-gated router-wide; the un-gated health router
# keeps GET /api/v1/optical/health public.
from app.api.v1.optical import health_router as optical_health_router
from app.api.v1.optical import router as optical_router

app.include_router(optical_router)
app.include_router(optical_health_router)

# Structural analysis (XRD) — Bragg + Scherrer, /api/v1/structural/*.
# Auth-gated router-wide; the un-gated health router keeps
# GET /api/v1/structural/health public.
from app.api.v1.structural import health_router as structural_health_router
from app.api.v1.structural import router as structural_router

app.include_router(structural_router)
app.include_router(structural_health_router)

# Register CVD router (already has /api/v1/cvd prefix)
app.include_router(cvd_router)
app.include_router(cvd_overview_router)

# Register Diffusion router (already has /api/v1/diffusion prefix). The
# un-gated health router keeps GET /api/v1/diffusion/health public while
# everything else requires auth.
app.include_router(diffusion_router)
app.include_router(diffusion_health_router)

# Register Oxidation router (already has /api/v1/oxidation prefix). The
# un-gated health router keeps GET /api/v1/oxidation/health public while
# everything else requires auth.
app.include_router(oxidation_router)
app.include_router(oxidation_health_router)

# Register SPC router (already has /api/v1/spc prefix)
app.include_router(spc_router, prefix="/api/v1/spc")
# Alias mount so the frontend proxy can reach the analysis SPC via a same-path
# rewrite (/api/v1/analysis-spc/* -> :8001/api/v1/analysis-spc/*).
app.include_router(spc_router, prefix="/api/v1/analysis-spc")

# Register Calibration router (already has /api/v1/calibration prefix)
app.include_router(calibration_router)

# Register Predictive Maintenance router (already has /api/v1/predictive-maintenance prefix)
app.include_router(predictive_maintenance_router)

# Register PVD router (already has /api/pvd prefix)
app.include_router(pvd_router)

# Register CMP router (already has /api/cmp prefix). The un-gated health
# router keeps GET /api/cmp/health public while everything else requires auth.
app.include_router(cmp_router)
app.include_router(cmp_health_router)

# Register STDF router (already has /api/v1/stdf prefix)
app.include_router(stdf_router)

# Register Electrical router (already has /api/v1/electrical prefix)
app.include_router(electrical_router)

# Phase 6.2: admin retention controls (kill switch + status).
from .routers.admin_retention import router as admin_retention_router  # noqa: E402

app.include_router(admin_retention_router)

# Phase 7.2: browser error sink for the web client's ErrorBoundary /
# Next.js error.tsx files / queryClient onError hook.
from .routers.client_errors import router as client_errors_router  # noqa: E402

app.include_router(client_errors_router)

# Phase 5.2: /metrics + Prometheus instrumentation. Mount AFTER routers
# so the instrumentator sees the full route map for path templating.
setup_metrics(app, service_name="analysis")

# Phase A6: OpenTelemetry tracing. Wired AFTER routers (FastAPI
# auto-instrumentor reads the route map for span naming) and AFTER
# the metrics setup so a single request produces one Prometheus
# histogram observation AND one trace, both correlatable by request_id.
# No-op when OTEL_DISABLED=true (default for unit tests / air-gapped
# on-prem deployments).
setup_tracing(service_name="analysis", fastapi_app=app)


@app.get("/")
async def root():
    return {
        "service": "analysis",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "automl": "/api/v1/automl",
            "explainability": "/api/v1/explainability",
            "ab_testing": "/api/v1/ab-testing",
            "monitoring": "/api/v1/monitoring",
            "simulation": "/api/v1/simulation",
            "runs": "/api/v1/runs",
            "calibrations": "/api/v1/calibrations",
            "cvd": "/api/v1/cvd",
            "cvd_docs": "/api/v1/cvd/docs (See /docs for full API)",
            "diffusion": "/api/v1/diffusion",
            "diffusion_docs": "/api/v1/diffusion/docs (See /docs for full API)",
            "oxidation": "/api/v1/oxidation",
            "oxidation_docs": "/api/v1/oxidation/docs (See /docs for full API)",
            "spc": "/api/v1/spc",
            "spc_docs": "/api/v1/spc/docs (See /docs for full API)",
            "calibration": "/api/v1/calibration",
            "calibration_docs": "/api/v1/calibration/docs (See /docs for full API)",
            "predictive_maintenance": "/api/v1/predictive-maintenance",
            "predictive_maintenance_docs": "/api/v1/predictive-maintenance/docs (See /docs for full API)",
            "pvd": "/api/pvd",
            "pvd_docs": "/api/pvd/docs (See /docs for full API - Physical Vapor Deposition Analytics)",
            "cmp": "/api/cmp",
            "cmp_docs": "/api/cmp/docs (See /docs for full API - Chemical Mechanical Planarization Analytics)",
        },
    }


@app.get("/health")
async def health():
    """Liveness: the process is up. No dependency checks (a DB blip must
    not trigger a pod restart)."""
    return {"status": "healthy", "service": "analysis"}


@app.get("/ready")
async def ready():
    """Readiness: the pod can serve traffic — database and required indexes available.

    Phase 5.2: the k8s Deployment's readinessProbe targeted /ready, which
    did not exist, so pods never became Ready (rollout stuck). A failing
    DB check returns 503 so the pod is pulled from the Service endpoints
    until the dependency recovers, without restarting the container.
    """
    from fastapi import Response
    from sqlalchemy import text

    from services.shared.db.base import SessionLocal

    from app.research.materials import preflight

    try:
        # Do not hold a pooled application connection during file checks.
        # Unchanged indexes take only a stat and a verification cache hit.
        if "SPECTRA_REQUIRED_MATERIALS" in os.environ:
            await asyncio.to_thread(preflight)
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return {"status": "ready", "service": "analysis"}
    except Exception as exc:  # noqa: BLE001 — return only a dependency status
        logger.warning("Readiness check failed (%s)", type(exc).__name__)
        return Response(
            content='{"status": "not_ready", "service": "analysis"}',
            media_type="application/json",
            status_code=503,
        )

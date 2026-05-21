"""Main FastAPI application for Process Control service."""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _is_simulation_mode() -> bool:
    """Read SIMULATION_MODE env var. Defaults to True for safety."""
    raw = os.getenv("SIMULATION_MODE", "true").strip().lower()
    return raw in ("true", "1", "yes", "on")


async def startup_hardware(app: FastAPI) -> None:
    """Initialize hardware drivers (or HIL simulators in SIMULATION_MODE).

    This is called once during FastAPI lifespan startup. It populates
    `app.state.hardware` with a small dict describing which mode the
    service is running in. Concrete drivers / HIL simulators are lazily
    constructed by individual Celery tasks (see app/tasks/) — this hook
    doesn't pre-allocate them. It exists so we have a single place to
    fail fast if production hardware can't be reached.
    """
    sim = _is_simulation_mode()
    app.state.hardware = {
        "simulation_mode": sim,
        "started_at": None,
    }
    if sim:
        logger.info(
            "startup_hardware: SIMULATION_MODE=true; HIL drivers will be lazily constructed by Celery tasks"
        )
    else:
        # Production hardware path — verify drivers can be imported and
        # at least construct without hitting the wire. Real connection
        # happens per-run inside Celery tasks.
        try:
            from app.drivers.ion_implant_driver import IonImplantDriver  # noqa: F401
            from app.drivers.rtp_driver import RTPDriver  # noqa: F401

            logger.info(
                "startup_hardware: SIMULATION_MODE=false; production driver modules importable"
            )
        except ImportError as exc:
            logger.error("startup_hardware: failed to import production drivers: %s", exc)
            raise


async def shutdown_hardware(app: FastAPI) -> None:
    """Cleanly disconnect from any drivers held in app.state.

    Currently a no-op since drivers are constructed per-run inside
    Celery tasks rather than held on app.state. Kept as a hook so
    future per-run state (e.g. open WebSocket connections to
    instruments) can be torn down here.
    """
    state = getattr(app.state, "hardware", None)
    if state is None:
        return
    logger.info("shutdown_hardware: cleaning up (simulation_mode=%s)", state.get("simulation_mode"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Process Control service...")
    await startup_hardware(app)
    logger.info("Process Control service startup complete")
    try:
        yield
    finally:
        logger.info("Shutting down Process Control service...")
        await shutdown_hardware(app)
        logger.info("Process Control service shutdown complete")


app = FastAPI(
    title="SPECTRA-Lab Process Control Service",
    description="RTP and Ion Implantation control system with SPC and Virtual Metrology",
    version="1.0.0",
    lifespan=lifespan,
)

# Phase 4.2: rate limiting, request-ID, structlog, CORS allowlist.
# process_control's `from app.X` import namespace makes
# `from services.shared.middleware import ...` work because the
# Dockerfile sets PYTHONPATH=/app:/app/services/shared and lays out
# the shared dir at /app/services/shared.
from slowapi.errors import RateLimitExceeded  # noqa: E402
from services.shared.middleware import (  # noqa: E402
    RequestIDMiddleware,
    build_cors_allowlist,
    configure_logging,
    limiter,
    rate_limit_exception_handler,
)
from services.shared.observability import setup_metrics, setup_tracing  # noqa: E402

configure_logging(service_name="process_control")

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exception_handler)
app.add_middleware(RequestIDMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=build_cors_allowlist(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modern routers (RBAC + Celery + WebSocket — implemented in Session 2.2 era).
from app.routers.ion import router as ion_router  # noqa: E402
from app.routers.rtp import router as rtp_router  # noqa: E402
from app.routers.jobs import router as jobs_router  # noqa: E402
from app.routers.websocket import router as websocket_router  # noqa: E402

# SCPI benchtop-instrument router — closes the HTTP -> driver loop.
# Defaults to SIMULATION_MODE; toggles to real-hardware VisaTransport
# when SIMULATION_MODE=false and per-instrument VISA addresses are
# configured via INSTRUMENT_<ID>_VISA_ADDRESS env vars.
from app.routers.instruments import router as instruments_router  # noqa: E402

# Equipment HTTP API (PR #43). Exposes the equipment / events / alarms
# tables created in #36; consumed by the LIMS Equipment dashboard.
from app.routers.equipment import router as equipment_router  # noqa: E402

app.include_router(ion_router)
app.include_router(rtp_router)
app.include_router(jobs_router)
app.include_router(websocket_router)
app.include_router(instruments_router)
app.include_router(equipment_router)

# SPC + VM + Safety endpoints. These are real (no longer stubs as of
# Session 2.2). The legacy implant_router and rtp_router that lived in
# api/endpoints.py have been removed — their surface is fully covered
# by app/routers/ion.py and app/routers/rtp.py.
from app.api.endpoints import spc_router, vm_router  # noqa: E402
from app.api.safety_endpoints import safety_router  # noqa: E402

app.include_router(spc_router)
app.include_router(vm_router)
app.include_router(safety_router)

# Phase 5.2: /metrics + Prometheus instrumentation. Mount AFTER
# routers so the instrumentator sees the full route map.
setup_metrics(app, service_name="process_control")

# Phase A6: OpenTelemetry tracing. No-op when OTEL_DISABLED=true.
setup_tracing(service_name="process_control", fastapi_app=app)


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "process-control",
        "version": "1.0.0",
        "simulation_mode": getattr(app.state, "hardware", {}).get("simulation_mode", True),
    }


@app.get("/")
async def root():
    return {
        "message": "SPECTRA-Lab Process Control Service",
        "modules": ["Ion Implantation", "RTP", "SPC", "Virtual Metrology", "Safety"],
        "documentation": "/docs",
        "simulation_mode": getattr(app.state, "hardware", {}).get("simulation_mode", True),
        "status": "operational",
    }

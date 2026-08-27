"""
SPECTRA-Lab LIMS API - Main application.

All four resource routers (samples, recipes, sops, eln) are wired in below.
The "temporarily disabled" note that was here through Session 1.x has been
removed: the routers were always fully implemented, just unwired.

Each router declares its own prefix (`/api/samples`, `/api/recipes`, etc.).
"""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded
from starlette.middleware.sessions import SessionMiddleware

from .api import (
    account_router,
    auth_router,
    samples_router,
    recipes_router,
    sops_router,
    eln_router,
    users_router,
    signatures_router,
    custody_router,
    reports_router,
    search_router,
    notifications_router,
)
from services.shared.auth.oidc_routes import oidc_router
from services.shared.middleware import (
    RequestIDMiddleware,
    build_cors_allowlist,
    configure_logging,
    limiter,
    rate_limit_exception_handler,
)
from services.shared.observability import setup_metrics, setup_tracing

# structlog setup — once at import time so any module-level loggers
# created later inherit the config. (Session 4.2)
configure_logging(service_name="lims")

app = FastAPI(
    title="SPECTRA-Lab LIMS API",
    version="1.0.0",
    description="Laboratory Information Management System API for SPECTRA-Lab Platform",
)

# Rate limiting (Session 4.2). Order matters: limiter is registered as
# app state and via the exception handler before middleware so the 429
# JSON body works even if a middleware error blocks the handler.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exception_handler)

# Request-ID middleware (Session 4.2). Must be the OUTERMOST middleware
# so the contextvar binds before any other code runs.
app.add_middleware(RequestIDMiddleware)

# Sessions for the OIDC login flow (state + nonce storage). Uses
# JWT_SECRET as the session-cookie signing key — same secret already
# rotated in deployment, so no extra config burden.
from services.shared.config import require_secret  # noqa: E402

app.add_middleware(
    SessionMiddleware,
    secret_key=require_secret("JWT_SECRET"),  # 4.4: rejects placeholders in prod
    same_site="lax",
    https_only=os.getenv("ENVIRONMENT", "development") == "production",
)

# CORS allowlist driven by the ALLOWED_ORIGINS env var (Session 4.2).
# Default in dev: localhost:3000-3012. Wildcards are explicitly rejected
# by build_cors_allowlist().
app.add_middleware(
    CORSMiddleware,
    allow_origins=build_cors_allowlist(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(account_router)
app.include_router(oidc_router)
app.include_router(samples_router)
app.include_router(recipes_router)
app.include_router(sops_router)
app.include_router(eln_router)
app.include_router(users_router)
app.include_router(signatures_router)
app.include_router(custody_router)
app.include_router(reports_router)
app.include_router(search_router)
app.include_router(notifications_router)

# Phase 5.2: /metrics + Prometheus instrumentation. Mount AFTER routers
# so the instrumentator sees the full route map for path templating.
setup_metrics(app, service_name="lims")

# Phase A6: OpenTelemetry tracing. No-op when OTEL_DISABLED=true.
setup_tracing(service_name="lims", fastapi_app=app)


@app.get("/")
async def root():
    return {
        "service": "lims",
        "version": "1.0.0",
        "status": "running",
        "endpoints": [
            "/api/auth/login",
            "/api/samples",
            "/api/samples/{sample_id}/wafers",
            "/api/recipes",
            "/api/recipes/{recipe_id}/request-approval",
            "/api/recipes/{recipe_id}/approve",
            "/api/recipes/{recipe_id}/reject",
            "/api/recipes/{recipe_id}/approvals",
            "/api/sops",
            "/api/eln",
            "/api/eln/{entry_id}/sign",
            "/health",
        ],
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "lims"}

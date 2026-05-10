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
from starlette.middleware.sessions import SessionMiddleware

from .api import auth_router, samples_router, recipes_router, sops_router, eln_router
from services.shared.auth.oidc_routes import oidc_router

app = FastAPI(
    title="SPECTRA-Lab LIMS API",
    version="1.0.0",
    description="Laboratory Information Management System API for SPECTRA-Lab Platform",
)

# Sessions for the OIDC login flow (state + nonce storage). Uses
# JWT_SECRET as the session-cookie signing key — same secret already
# rotated in deployment, so no extra config burden.
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("JWT_SECRET", "dev-secret-change-in-production"),
    same_site="lax",
    https_only=os.getenv("ENVIRONMENT", "development") == "production",
)

# CORS — wildcard remains for now; Session 4.2 will scope this to an allowlist.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(oidc_router)
app.include_router(samples_router)
app.include_router(recipes_router)
app.include_router(sops_router)
app.include_router(eln_router)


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

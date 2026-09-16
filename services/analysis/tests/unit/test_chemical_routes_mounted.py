"""Regression test for the chemical analysis routers.

Two bugs kept the chemical (SIMS/RBS/NAA/etch bulk + XPS/XRF surface) endpoints
from ever serving:
  1. `from scipy.integrate import trapz` — removed in scipy>=1.14, so the module
     raised ImportError and could not be imported at all.
  2. The endpoints lived on standalone FastAPI apps that were never mounted into
     the analysis service, so /api/{sims,xps,...}/* 404'd.

This pins the fix: the modules import (trapz alias works) and expose their
routes, which app/main.py grafts onto the analysis app. CI-safe: no DB models
imported, scipy is a declared dependency.
"""

from __future__ import annotations


def test_bulk_chemical_router_exposes_routes():
    from app.methods.chemical.bulk_analysis import app as bulk

    paths = {r.path for r in bulk.router.routes if hasattr(r, "path")}
    assert "/api/sims/analyze" in paths
    assert "/api/rbs/analyze" in paths
    assert "/api/naa/analyze" in paths
    assert "/api/etch/analyze" in paths


def test_surface_chemical_router_exposes_routes():
    from app.methods.chemical.surface_analysis import app as surface

    paths = {r.path for r in surface.router.routes if hasattr(r, "path")}
    assert "/api/xps/analyze" in paths
    assert "/api/xrf/analyze" in paths


# ---------------------------------------------------------------------------
# Audit 2026-09-15, finding C3: these endpoints used to ignore their request
# body, analyse a hardcoded synthetic profile, and return {"status":"success"}.
# They now refuse honestly. These tests pin that they never regress into
# returning a fabricated result.
# ---------------------------------------------------------------------------


def _analyze_endpoints():
    from app.methods.chemical.bulk_analysis import app as bulk
    from app.methods.chemical.surface_analysis import app as surface

    out = []
    for mod in (bulk, surface):
        for route in mod.router.routes:
            path = getattr(route, "path", "")
            if path.endswith("/analyze"):
                out.append((path, route))
    return out


def test_every_analyze_endpoint_refuses_instead_of_fabricating():
    """Each handler raises 501 rather than returning synthetic data."""
    import inspect

    from fastapi import HTTPException

    endpoints = _analyze_endpoints()
    assert len(endpoints) == 6, f"expected 6 analyze endpoints, found {len(endpoints)}"

    for path, route in endpoints:
        src = inspect.getsource(route.endpoint)
        assert "_not_wired" in src, f"{path} no longer refuses honestly"
        # The fabrication signature: calling a simulator inside the handler.
        assert "simulate_" not in src, f"{path} calls a simulator in the request path"
        assert '"status": "success"' not in src, f"{path} still claims success"

    # And the refusal really is a 501.
    from app.methods.chemical.bulk_analysis import _not_wired

    exc = _not_wired("SIMS", "sims")
    assert isinstance(exc, HTTPException)
    assert exc.status_code == 501
    assert "synthetic" in exc.detail


def test_analyze_endpoints_require_authentication():
    """They were anonymous compute sinks on a public port."""
    import inspect

    for path, route in _analyze_endpoints():
        sig = inspect.signature(route.endpoint)
        assert "current_user" in sig.parameters, f"{path} is still unauthenticated"


def test_labelled_simulators_are_still_available():
    """The honest way to get synthetic spectra must survive the fix."""
    from app.methods.chemical.bulk_analysis import app as bulk
    from app.methods.chemical.surface_analysis import app as surface

    paths = {r.path for m in (bulk, surface) for r in m.router.routes if hasattr(r, "path")}
    for p in (
        "/api/simulator/sims",
        "/api/simulator/rbs",
        "/api/simulator/xps",
        "/api/simulator/xrf",
    ):
        assert p in paths

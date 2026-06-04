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

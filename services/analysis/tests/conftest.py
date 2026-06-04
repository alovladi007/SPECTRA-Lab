"""
Shared pytest fixtures for SPECTRA-Lab tests.

Provides common fixtures for:
- Database sessions
- Test data
- Mock objects
- Temporary files
"""

import sys
from pathlib import Path

# Make the analysis service's `app` package importable as a top-level module
# (the app's own code uses `from app.X` / `from db.X` style imports). Without
# this, bare-`app` imports in test modules only resolved by collection-order
# luck — whichever test happened to insert the path first — so an
# alphabetically-early test (e.g. test_cvd_*) could fail to collect with
# "No module named 'app'". Doing it in conftest runs before ANY collection.
_ANALYSIS_ROOT = Path(__file__).resolve().parent.parent  # services/analysis
if str(_ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_ROOT))

# Make the postgres-only column types (JSONB / UUID / ARRAY) renderable on the
# SQLite test dialect so tests can `Base.metadata.create_all()` the REAL ORM
# models (CVD, predictive-maintenance, oxidation, diffusion, ...) instead of
# duck-typed stand-ins. Previously, importing any of those models registered
# JSONB/UUID tables on the shared metadata that SQLite couldn't render, so a
# create_all() in an unrelated test (e.g. test_stdf) blew up with
# "can't render element of type JSONB". These @compiles hooks affect ONLY the
# SQLite dialect used in tests — postgres DDL and the real migrations are
# untouched.
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID  # noqa: E402
from sqlalchemy.ext.compiler import compiles  # noqa: E402


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL shim
    return "JSON"


@compiles(UUID, "sqlite")
def _compile_uuid_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL shim
    return "CHAR(36)"


@compiles(ARRAY, "sqlite")
def _compile_array_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL shim
    return "JSON"


import pytest
import tempfile
from datetime import datetime
from uuid import uuid4


@pytest.fixture
def temp_dir():
    """Create temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def test_uuid():
    """Generate test UUID."""
    return uuid4()


@pytest.fixture
def test_timestamp():
    """Generate test timestamp."""
    return datetime.utcnow()


@pytest.fixture
def sample_recipe_data():
    """Sample CVD recipe data for testing."""
    return {
        "process_type": "cvd",
        "temperature_c": 600.0,
        "pressure_torr": 2.0,
        "nh3_flow_sccm": 100.0,
        "sih4_flow_sccm": 50.0,
        "duration_minutes": 30.0,
        "target_thickness_nm": 500.0,
    }


@pytest.fixture
def sample_telemetry_data():
    """Sample telemetry data for testing."""
    return {
        "timestamp": datetime.utcnow().isoformat(),
        "temperature_c": 605.0,
        "pressure_torr": 2.05,
        "nh3_flow_sccm": 98.0,
        "sih4_flow_sccm": 51.0,
        "rf_power_w": 250.0,
    }


@pytest.fixture
def sample_spc_data():
    """Sample SPC measurement data."""
    import numpy as np

    np.random.seed(42)
    return {
        "values": np.random.normal(100.0, 2.0, 30).tolist(),
        "target": 100.0,
        "ucl": 106.0,
        "lcl": 94.0,
        "usl": 110.0,
        "lsl": 90.0,
    }


# Mark tests by type
def pytest_collection_modifyitems(config, items):
    """Auto-mark tests based on file path."""
    for item in items:
        # Mark unit tests
        if "tests/unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)

        # Mark integration tests
        if "tests/integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)

        # Mark by module
        if "oxidation" in str(item.fspath):
            item.add_marker(pytest.mark.physics)

        if "spc_fdc_r2r" in str(item.fspath):
            item.add_marker(pytest.mark.control)

        if "fair_export" in str(item.fspath):
            item.add_marker(pytest.mark.export)

        if "rate_limiting" in str(item.fspath):
            item.add_marker(pytest.mark.api)

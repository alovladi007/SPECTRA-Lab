"""
Chemical Mechanical Planarization (CMP) Module
Complete analytics, optimization, and monitoring for CMP processes
"""

__version__ = "1.0.0"

from spectra.modules.cmp import (
    models,
    schemas,
    config,
    ingestion,
    analytics,
    fdc_timeseries,
    doe,
    models_ml,
    optimization,
    services,
    routers
)

__all__ = [
    "models",
    "schemas",
    "config",
    "ingestion",
    "analytics",
    "fdc_timeseries",
    "doe",
    "models_ml",
    "optimization",
    "services",
    "routers"
]

"""Shared observability primitives — Phase 5.2.

Standard FastAPI HTTP metrics (request count, duration, in-progress)
plus SPECTRA-specific domain counters/histograms/gauges. Each service
calls `setup_metrics(app, service_name=...)` once at startup; that
function:

  - mounts `/metrics` (Prometheus exposition format)
  - registers HTTP-level instrumentation via prometheus-fastapi-instrumentator
  - declares the shared domain metrics on import (idempotent)

Domain metrics live in metrics.py and can be incremented from anywhere:

    from services.shared.observability import RUN_COUNT, RUN_DURATION_SECONDS

    RUN_COUNT.labels(service="analysis", module="cvd", status="succeeded").inc()
    RUN_DURATION_SECONDS.labels(service="analysis", module="cvd", tool="LPCVD-1").observe(420.5)

Celery instrumentation is in celery_metrics.py (5.2 wires it via
celery signals so per-task latency lands in Prometheus without code
changes inside each task).
"""

from .metrics import (
    setup_metrics,
    # HTTP / framework
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_IN_PROGRESS,
    # SPECTRA domain
    RUN_COUNT,
    RUN_DURATION_SECONDS,
    SPC_ALERTS_TOTAL,
    CELERY_TASK_DURATION_SECONDS,
    CELERY_QUEUE_DEPTH,
    WEBSOCKET_CONNECTIONS,
    DB_POOL_SATURATION,
)
from .tracing import (
    get_tracer,
    is_initialized,
    setup_tracing,
)

__all__ = [
    # Metrics (Phase 5.2)
    "setup_metrics",
    "HTTP_REQUESTS_TOTAL",
    "HTTP_REQUEST_DURATION_SECONDS",
    "HTTP_IN_PROGRESS",
    "RUN_COUNT",
    "RUN_DURATION_SECONDS",
    "SPC_ALERTS_TOTAL",
    "CELERY_TASK_DURATION_SECONDS",
    "CELERY_QUEUE_DEPTH",
    "WEBSOCKET_CONNECTIONS",
    "DB_POOL_SATURATION",
    # Tracing (Phase A6)
    "get_tracer",
    "is_initialized",
    "setup_tracing",
]

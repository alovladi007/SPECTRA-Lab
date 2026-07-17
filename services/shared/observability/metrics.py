"""Prometheus metrics for the SPECTRA-Lab platform — Phase 5.2.

Two layers:

1. **HTTP / framework metrics** — wired automatically by
   `prometheus-fastapi-instrumentator`. Per-route request count,
   latency histogram, in-progress gauge. Names are standardized so
   one Grafana dashboard works across every service.

2. **SPECTRA-specific domain metrics** — declared as module-level
   Counter / Histogram / Gauge so any code path can `.inc()` /
   `.observe()` / `.set()` them. The labels are designed for the
   dashboards in Phase 5.3.

Why module-level metric objects: the prometheus_client library's
default registry de-duplicates by name. Importing the module from
two different services in the same process (rare; only happens in
tests) reuses the same Counter instance — safe by design. In
separate processes (the normal case), each service's exporter
publishes its own.

Bucket choices for histograms:

    HTTP duration buckets (seconds): tuned for API endpoints (most
        calls finish under 1s; tails matter for slow ML inference).
    Run duration buckets (seconds): tuned for process runs (CVD,
        diffusion, oxidation typically take minutes to hours).
    Celery task buckets: similar to run duration but with shorter
        head buckets for fast control-loop tasks.
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram

# ============================================================================
# HTTP / framework metrics
# ============================================================================
# These names follow the prometheus-fastapi-instrumentator defaults so
# the standard dashboards on Grafana Hub work without renaming. Custom
# code paths shouldn't touch these directly — the instrumentator wires
# them at request time.

HTTP_REQUESTS_TOTAL = Counter(
    "spectra_http_requests_total",
    "Total HTTP requests by method, path, and status code.",
    ["service", "method", "path", "status"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "spectra_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ["service", "method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

HTTP_IN_PROGRESS = Gauge(
    "spectra_http_in_progress",
    "HTTP requests currently being handled.",
    ["service"],
)


# ============================================================================
# SPECTRA-specific domain metrics
# ============================================================================

# Process runs (CVD / Diffusion / Oxidation / Ion / RTP / PVD / CMP).
# Increment from the run-completion code path:
#     RUN_COUNT.labels(service="analysis", module="cvd",
#                      status="succeeded", tool="LPCVD-1").inc()
RUN_COUNT = Counter(
    "spectra_runs_total",
    "Process runs by service, module (cvd/diffusion/oxidation/etc), status, and tool.",
    ["service", "module", "status", "tool"],
)

# Run duration histogram. Buckets cover seconds (control loops) up
# through 8h (deep diffusion runs). Anything longer is bucket-overflow
# and is fine — the +Inf bucket captures it.
RUN_DURATION_SECONDS = Histogram(
    "spectra_run_duration_seconds",
    "Process run duration in seconds.",
    ["service", "module", "tool"],
    buckets=(
        1.0,
        5.0,
        10.0,
        30.0,
        60.0,  # seconds
        300.0,
        900.0,
        1800.0,  # minutes
        3600.0,
        7200.0,
        14400.0,
        28800.0,  # hours up to 8h
    ),
)

# SPC alerts. Increment when a Western Electric rule fires:
#     SPC_ALERTS_TOTAL.labels(service="process_control",
#                              rule="Rule 1", severity="critical").inc()
SPC_ALERTS_TOTAL = Counter(
    "spectra_spc_alerts_total",
    "SPC rule violations by rule name and severity.",
    ["service", "rule", "severity"],
)

# Celery task latency. Wired automatically by celery_metrics.py via
# Celery signals — no need to instrument inside individual tasks.
CELERY_TASK_DURATION_SECONDS = Histogram(
    "spectra_celery_task_duration_seconds",
    "Celery task execution duration in seconds.",
    ["task_name", "queue", "status"],
    buckets=(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0, 900.0, 3600.0),
)

# Celery queue depth — gauge updated by a periodic task or via a
# separate celery-exporter container. Phase 5.2 declares the metric;
# 5.3 wires the actual scraper.
CELERY_QUEUE_DEPTH = Gauge(
    "spectra_celery_queue_depth",
    "Pending Celery tasks per queue.",
    ["queue"],
)

# WebSocket active connections. Increment on connect, decrement on
# disconnect, in services/process_control/app/routers/websocket.py.
WEBSOCKET_CONNECTIONS = Gauge(
    "spectra_websocket_connections",
    "Active WebSocket connections.",
    ["service", "endpoint"],
)

# DB connection pool saturation (0.0 = empty, 1.0 = all checked out).
# Set by a background task that polls SQLAlchemy's pool stats.
DB_POOL_SATURATION = Gauge(
    "spectra_db_pool_saturation",
    "Fraction of DB pool connections currently checked out.",
    ["service"],
)


# ============================================================================
# Setup helper
# ============================================================================


def setup_metrics(
    app: FastAPI, service_name: str, *, excluded_paths: Optional[list[str]] = None
) -> None:
    """Wire prometheus-fastapi-instrumentator + /metrics for a FastAPI app.

    Args:
        app: the FastAPI app
        service_name: short label (matches the configure_logging arg)
        excluded_paths: paths to skip from HTTP metrics. Defaults to
            ["/metrics", "/health", "/ready"] — the noisy probes that
            don't represent meaningful traffic.

    Idempotent: calling twice is harmless because the instrumentator
    instance attaches to the app and ignores duplicate `.expose()`
    calls.
    """
    from prometheus_fastapi_instrumentator import Instrumentator

    if excluded_paths is None:
        excluded_paths = ["/metrics", "/health", "/ready"]

    # Build the instrumentator. The default metrics it emits use the
    # `http_requests_total` / `http_request_duration_seconds` names —
    # we leave those in place for compatibility with the standard
    # Grafana FastAPI dashboard, and add our spectra_* metrics on top
    # via the module-level Counter / Histogram declarations above.
    instr = Instrumentator(
        should_group_status_codes=False,
        should_ignore_untemplated=False,
        should_respect_env_var=False,  # always-on; LOG_LEVEL doesn't gate metrics
        should_instrument_requests_inprogress=True,
        excluded_handlers=excluded_paths,
        inprogress_name=f"spectra_http_inprogress_{service_name}",
        inprogress_labels=False,
    )

    # Phase 5.4: the instrumentator emits its OWN default metric names
    # (http_requests_total / http_request_duration_seconds). The alert rules
    # in infra/prometheus/alerts.yml query the spectra_* names declared above,
    # which NOTHING incremented — so HighErrorRate / HighRequestLatency could
    # never fire. This hook populates the spectra_* metrics on every request,
    # making those alerts real. Paths are templated (route pattern, not the
    # raw URL) to keep cardinality bounded.
    def _populate_spectra_http(info) -> None:
        method = info.request.method
        path = info.modified_handler or info.request.url.path
        status = str(info.response.status_code if info.response else 0)
        HTTP_REQUESTS_TOTAL.labels(
            service=service_name, method=method, path=path, status=status
        ).inc()
        if info.modified_duration is not None:
            HTTP_REQUEST_DURATION_SECONDS.labels(
                service=service_name, method=method, path=path
            ).observe(info.modified_duration)

    instr.add(_populate_spectra_http)
    instr.instrument(app)
    instr.expose(app, endpoint="/metrics", include_in_schema=False)

    # Also seed the in-progress gauge label so it shows up in /metrics
    # even before the first request arrives.
    HTTP_IN_PROGRESS.labels(service=service_name).set(0)

    # Phase 5.4: populate spectra_db_pool_saturation at scrape time from the
    # shared SQLAlchemy engine's pool. DatabasePoolNearExhaustion queried this
    # gauge but nothing ever set it. A Gauge callback keeps it current with
    # zero per-request overhead.
    def _pool_saturation() -> float:
        try:
            from services.shared.db.base import get_engine

            pool = get_engine().pool
            checked_out = pool.checkedout()
            capacity = pool.size() + pool.overflow()
            return (checked_out / capacity) if capacity > 0 else 0.0
        except Exception:  # noqa: BLE001 — a metrics scrape must never raise
            return 0.0

    DB_POOL_SATURATION.labels(service=service_name).set_function(_pool_saturation)

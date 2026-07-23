"""OpenTelemetry tracing setup — Phase A6.

One-call initializer for distributed tracing across the three FastAPI
services plus Celery. Each service main.py does:

    from services.shared.observability import setup_tracing
    setup_tracing(service_name="analysis", fastapi_app=app)

and from that point on:

  - every HTTP request gets a root span (FastAPI auto-instrumentation),
  - every SQLAlchemy query gets a child span,
  - every Celery task gets a span linked to the dispatch parent via
    the standard W3C TraceContext propagation,
  - every Redis call gets a span.

Spans are exported to whatever `$OTEL_EXPORTER_OTLP_ENDPOINT` points
at (Tempo / Jaeger / vendor OTLP receiver). When that env var is
unset, spans go to the ConsoleSpanExporter — useful for local
inspection without standing up a collector.

The whole thing is a no-op when `$OTEL_DISABLED=true`, which is the
default for the unit test suite (so tests don't pollute a collector
or fill stdout) and the correct posture for air-gapped on-prem
deployments that don't ship telemetry off-site.

Why a separate module and not just rely on `opentelemetry-distro`'s
auto-init: we want explicit control of service.name, deployment.env,
and the auto-instrument set. The distro is heavier-weight and gives
us less freedom over the resource attributes. This module is ~80
lines and does exactly what we need.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# Import-guarded: a service must NEVER fail to boot because the telemetry
# stack isn't installed (the DoD compose check caught all three backends
# crashlooping on exactly this). When opentelemetry is absent every helper
# degrades to a no-op and setup_tracing logs one warning.
try:
    from opentelemetry import trace

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in slim containers
    trace = None  # type: ignore[assignment]
    _OTEL_AVAILABLE = False

# Module-level guard so a service that gets re-imported (e.g. in tests
# or via gunicorn worker re-fork) doesn't double-register instrumentors.
_initialized = False


def is_initialized() -> bool:
    """Return True if `setup_tracing` has run successfully in this process."""
    return _initialized


class _NoopSpan:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def set_attribute(self, *a, **k):
        return None

    def record_exception(self, *a, **k):
        return None


class _NoopTracer:
    def start_as_current_span(self, *a, **k):
        return _NoopSpan()


def get_tracer(name: str = "spectra"):
    """Return a tracer for a module. Safe to call before/after setup —
    the OTel SDK gives back a no-op tracer when no provider is configured,
    and when opentelemetry isn't installed at all this returns a local
    no-op stand-in."""
    if not _OTEL_AVAILABLE:
        return _NoopTracer()
    return trace.get_tracer(name)


def setup_tracing(service_name: str, fastapi_app=None) -> None:
    """Initialize OTel tracing for `service_name`. Idempotent.

    Args:
        service_name: Goes into the OTLP resource as `service.name`.
            Pick a stable value per FastAPI service (e.g. "analysis",
            "lims", "process_control"). Drives the trace UI grouping.
        fastapi_app: Optional FastAPI app instance — when provided,
            the FastAPI auto-instrumentor wraps every route handler
            in a span. Skip this for Celery worker processes.

    Reads:
        OTEL_DISABLED: "true" turns this whole function into a no-op.
        OTEL_EXPORTER_OTLP_ENDPOINT: where to ship spans (OTLP/gRPC).
            When unset, falls back to stdout (ConsoleSpanExporter).
        OTEL_SERVICE_VERSION: optional, attached as resource attribute.
        DEPLOYMENT_ENV: optional, attached as resource attribute
            ("dev" / "staging" / "prod"). Defaults to "dev".
    """
    global _initialized
    if _initialized:
        return

    if not _OTEL_AVAILABLE:
        logger.warning(
            "opentelemetry is not installed — tracing disabled for %s "
            "(install the opentelemetry-* packages to enable it)",
            service_name,
        )
        _initialized = True
        return

    if os.getenv("OTEL_DISABLED", "").lower() == "true":
        logger.info("OTel tracing disabled via OTEL_DISABLED env var; skipping setup")
        # Mark as initialized so subsequent calls are no-ops too.
        _initialized = True
        return

    # Imported lazily because importing the SDK is non-trivial and we
    # want the OTEL_DISABLED short-circuit to be cheap.
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create(
        {
            SERVICE_NAME: service_name,
            "service.version": os.getenv("OTEL_SERVICE_VERSION", "0.0.0"),
            "deployment.environment": os.getenv("DEPLOYMENT_ENV", "dev"),
        }
    )
    provider = TracerProvider(resource=resource)

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if endpoint:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )

        # Batch processor is the production setting — single-span
        # processor would block the request hot-path on every commit.
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        export_target = f"OTLP/gRPC @ {endpoint}"
    else:
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

        # Dev fallback. Simple processor (synchronous) so the trace
        # appears in stdout right after the request finishes — easier
        # to read while iterating locally.
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        export_target = "stdout (no OTEL_EXPORTER_OTLP_ENDPOINT configured)"

    trace.set_tracer_provider(provider)

    _instrument_libraries(fastapi_app)

    _initialized = True
    logger.info(
        "OTel tracing initialized: service.name=%s, exporter=%s",
        service_name,
        export_target,
    )


def _instrument_libraries(fastapi_app) -> None:
    """Auto-instrument the libraries we care about. Each instrumentor
    is guarded by an ImportError catch so a service that doesn't ship
    one of these libraries (e.g. a worker without Redis) doesn't
    explode at startup."""

    if fastapi_app is not None:
        try:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(fastapi_app)
        except ImportError:
            logger.debug("opentelemetry-instrumentation-fastapi not installed; skipping")

    try:
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

        SQLAlchemyInstrumentor().instrument()
    except ImportError:
        logger.debug("opentelemetry-instrumentation-sqlalchemy not installed; skipping")

    try:
        from opentelemetry.instrumentation.celery import CeleryInstrumentor

        CeleryInstrumentor().instrument()
    except ImportError:
        logger.debug("opentelemetry-instrumentation-celery not installed; skipping")

    try:
        from opentelemetry.instrumentation.redis import RedisInstrumentor

        RedisInstrumentor().instrument()
    except ImportError:
        logger.debug("opentelemetry-instrumentation-redis not installed; skipping")


def _reset_for_tests() -> None:
    """Test-only: clear the initialized flag so a fresh `setup_tracing`
    can run with a different in-memory exporter. Not exported via the
    public API.
    """
    global _initialized
    _initialized = False
    # Force the next get_tracer() call to use a fresh provider.
    trace.set_tracer_provider(trace.NoOpTracerProvider())  # type: ignore[attr-defined]

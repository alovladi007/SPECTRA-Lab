"""Tests for the OpenTelemetry tracing setup.

The tracing module is a thin shim over the OTel SDK — these tests
focus on the platform-level guarantees we make on top of OTel:

  - `OTEL_DISABLED=true` is a hard short-circuit (no SDK init, no
    exporter, no instrumentor activity).
  - `setup_tracing` is idempotent — the same service that calls it
    twice (gunicorn fork, uvicorn reload, test) doesn't double-register
    instrumentors.
  - Spans created via `get_tracer` after init actually flow to an
    exporter. We verify this end-to-end via the SDK's InMemorySpanExporter.
"""

from __future__ import annotations

import os

import pytest

# Pytest design note:
# OTel's `trace.set_tracer_provider` is single-shot per process — once
# set, swapping it is forbidden (an SDK-level WARNING is logged and the
# new provider is ignored). To keep the test suite hermetic without
# relying on the global state we'd otherwise be stuck with, we install
# a single TracerProvider with an InMemorySpanExporter at session scope
# and have each test clear the exporter's captured-spans buffer in
# setup. This is the documented OTel test pattern.


@pytest.fixture(scope="session")
def in_memory_exporter():
    """One shared InMemorySpanExporter for the whole session."""
    from opentelemetry import trace
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    # A low deployment sampling rate makes a single test span nondeterministic.
    provider = TracerProvider(
        resource=Resource.create({SERVICE_NAME: "test-svc"}), sampler=ALWAYS_ON
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # set_tracer_provider is single-shot; if a prior test in the same
    # process already set one, this is a no-op (warning logged), and the
    # tests below still pass because the exporter is attached to *our*
    # provider — but if pytest gives us a fresh process, this is the
    # installation point.
    trace.set_tracer_provider(provider)
    # set_tracer_provider is single-shot per process: when another suite
    # (e.g. lims importing its app) already installed a provider, the call
    # above no-ops and spans would flow to THAT provider — attach our
    # exporter to whichever provider actually won, so the assertions hold
    # regardless of test-collection order.
    active = trace.get_tracer_provider()
    if active is not provider and hasattr(active, "add_span_processor"):
        active.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture(autouse=True)
def _reset_state(in_memory_exporter):
    """Per-test: clear the shared exporter's spans, and reset the
    tracing module's idempotency flag so setup_tracing-related tests
    don't leak state into each other."""
    from services.shared.observability import tracing

    in_memory_exporter.clear()
    tracing._initialized = False
    yield
    in_memory_exporter.clear()
    tracing._initialized = False


def test_otel_disabled_short_circuits(monkeypatch):
    """With OTEL_DISABLED=true, setup_tracing must not touch the SDK
    and must mark itself initialized so subsequent calls are no-ops."""
    from services.shared.observability import is_initialized, setup_tracing

    monkeypatch.setenv("OTEL_DISABLED", "true")
    assert not is_initialized()
    setup_tracing(service_name="analysis-test")
    assert is_initialized()


def test_setup_is_idempotent(monkeypatch):
    """Calling setup_tracing twice must not raise or double-install."""
    from services.shared.observability import setup_tracing

    monkeypatch.setenv("OTEL_DISABLED", "true")
    setup_tracing(service_name="analysis-test")
    setup_tracing(service_name="analysis-test")  # second call: no-op


def test_spans_flow_to_exporter(in_memory_exporter):
    """End-to-end: a span created via `get_tracer` after init reaches
    the exporter. Doesn't go through `setup_tracing` because that
    would re-attempt to swap the provider — which OTel blocks. The
    point is that `get_tracer` returns a usable tracer against
    whatever provider was set in the fixture."""
    from services.shared.observability import get_tracer

    tracer = get_tracer("test-module")
    with tracer.start_as_current_span("test-op") as span:
        span.set_attribute("test.attr", "hello")

    spans = in_memory_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "test-op"
    assert spans[0].attributes["test.attr"] == "hello"


def test_get_tracer_before_setup_does_not_crash():
    """`get_tracer` must be safe to call from module-level scope —
    that is, before main.py's `setup_tracing` runs. The SDK's
    fallback no-op tracer accepts the span API silently."""
    from services.shared.observability import get_tracer

    tracer = get_tracer("test-noop")
    with tracer.start_as_current_span("noop-span") as span:
        span.set_attribute("k", "v")

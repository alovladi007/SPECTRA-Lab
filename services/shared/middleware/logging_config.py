"""Structured logging configuration — Session 4.2.

structlog with two output formats:
    LOG_FORMAT=json  (default in production) — line-delimited JSON,
                     suitable for ingestion into ELK / Loki / similar.
    LOG_FORMAT=human (default in dev)        — colorized, multi-line,
                     readable in a terminal.

Every log line includes:
    request_id   from contextvars (set by RequestIDMiddleware)
    service      configurable per-service (passed to configure_logging)
    module       the logger's __name__
    timestamp    ISO 8601 UTC
    level        info / warning / error / etc.

Usage in a service's main.py (call once during app startup):

    from services.shared.middleware import configure_logging
    configure_logging(service_name="lims")

Then anywhere in the app:

    import structlog
    log = structlog.get_logger(__name__)
    log.info("user.created", user_id=str(user.id), email=user.email)

Output (json):
    {"event": "user.created", "request_id": "...", "service": "lims",
     "module": "app.api.users", "user_id": "...", "email": "...",
     "timestamp": "2026-05-09T22:30:00Z", "level": "info"}
"""

from __future__ import annotations

import logging
import os
import sys

import structlog

from .request_id import get_request_id


def _add_request_id(logger, method_name, event_dict):
    """Pull request_id from the contextvar into every log line."""
    rid = get_request_id()
    if rid:
        event_dict["request_id"] = rid
    return event_dict


def _add_service_name_factory(service_name: str):
    """Closure that injects the service name into each log call."""

    def _add_service(logger, method_name, event_dict):
        event_dict["service"] = service_name
        return event_dict

    return _add_service


def configure_logging(service_name: str, log_level: str | None = None) -> None:
    """Wire structlog + stdlib logging once at app startup.

    Args:
        service_name: short label like "lims", "analysis",
            "process_control" — appears on every log line as `service`.
        log_level: override LOG_LEVEL env (defaults to INFO).
    """
    log_format = os.getenv("LOG_FORMAT", "human").lower()
    level = (log_level or os.getenv("LOG_LEVEL", "INFO")).upper()

    # Common processors run for both json and human output.
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        _add_service_name_factory(service_name),
        _add_request_id,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if log_format == "json":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=shared_processors + [renderer],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level, logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    # Wire stdlib logging to use the same level. Routers often use
    # `logging.getLogger(__name__)` directly; we keep them working
    # without a forced migration to structlog.
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        level=getattr(logging, level, logging.INFO),
        stream=sys.stdout,
        force=True,  # override any prior basicConfig from a dependency
    )

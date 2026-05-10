"""Shared logging entrypoint — Phase 5.1.

The actual implementation lives in services/shared/middleware/logging_config.py
(authored in Session 4.2). This module re-exports it under the
build-plan-named home so callers can `from services.shared.logging
import configure_logging, get_logger`.

Usage:

    from services.shared.logging import configure_logging, get_logger

    configure_logging(service_name="analysis")
    log = get_logger(__name__)
    log.info("recipe_approved", recipe_id=str(r.id), approver=user.id)

The `get_logger` helper returns a structlog BoundLogger configured with
the shared processor chain (request_id from contextvars, service,
module, ISO timestamp, level). Calls accept structured kwargs:

    log.info("event_name", key1=value1, key2=value2)

NOT f-strings — those produce a single opaque string field that
breaks the JSON consumers Phase 5 builds toward.
"""

from __future__ import annotations

import structlog

from services.shared.middleware.logging_config import configure_logging

__all__ = ["configure_logging", "get_logger"]


def get_logger(name: str | None = None):
    """Return a structlog BoundLogger.

    Args:
        name: Optional module name. If omitted, structlog uses its
            default logger. Pass `__name__` for module-bound loggers.
    """
    if name is None:
        return structlog.get_logger()
    return structlog.get_logger(name)

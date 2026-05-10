"""Shared FastAPI middleware (Phase 4.2 — Session 4.2).

Each service mounts the same set:
    cors_allowlist        env-driven CORS allowlist (replaces wildcard)
    request_id            X-Request-ID propagation + structlog binding
    rate_limit            slowapi-based, per-route limits

All four pieces are designed to compose. See `apply_standard_middleware`
for the canonical wiring order.
"""

from .request_id import RequestIDMiddleware
from .rate_limit import limiter, rate_limit_exception_handler
from .cors import build_cors_allowlist
from .logging_config import configure_logging

__all__ = [
    "RequestIDMiddleware",
    "limiter",
    "rate_limit_exception_handler",
    "build_cors_allowlist",
    "configure_logging",
]

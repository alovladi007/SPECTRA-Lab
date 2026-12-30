"""Rate limiting via slowapi — Session 4.2.

Three tiers:

    Default global limit:           1000 requests/min per IP
    Auth login (IP-based):             5/min on /auth/login,
                                       5/min on /api/auth/login
                                      10/min on /auth/callback
    Heavy endpoints (per-user):       10/min on training jobs,
                                       data exports, model inference

Usage in a service's main.py:

    from services.shared.middleware import limiter, rate_limit_exception_handler
    from slowapi import _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exception_handler)

Then on a specific endpoint:

    from services.shared.middleware.rate_limit import login_limit

    @router.post("/login")
    @login_limit
    async def login(...):
        ...
"""

from __future__ import annotations

import os

from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from services.shared.config import is_production

# Default global limit. Configurable via env so prod can tighten it.
GLOBAL_RATE_LIMIT = os.getenv("RATE_LIMIT_GLOBAL", "1000/minute")
LOGIN_RATE_LIMIT = os.getenv("RATE_LIMIT_LOGIN", "5/minute")
CALLBACK_RATE_LIMIT = os.getenv("RATE_LIMIT_CALLBACK", "10/minute")
HEAVY_RATE_LIMIT = os.getenv("RATE_LIMIT_HEAVY", "10/minute")


def _key_func(request: Request) -> str:
    """Identify the rate-limit subject.

    For unauthenticated routes (login, callback): use client IP.
    For authenticated routes: use the user_id if available, else fall
    back to IP. This makes per-user limits actually per-user instead
    of "everyone behind a NAT shares a quota".
    """
    # request.state.user_id is set by the auth dependency (when
    # available). Fall back to remote address.
    user_id = getattr(request.state, "user_id", None)
    if user_id:
        return f"user:{user_id}"
    return f"ip:{get_remote_address(request)}"


def build_limiter() -> Limiter:
    """Share quotas across replicas when configured, without printing the Redis URL.

    Development and tests use process-local storage unless opted in. Avoid
    an automatic local fallback for a selected Redis deployment because it
    silently multiplies per-user quotas by the number of active replicas.
    """
    url = os.getenv("REDIS_URL", "").strip()
    default = "redis" if is_production() and url else "memory"
    store = os.getenv("SPECTRA_RATE_LIMIT_STORE", default).strip().lower()
    if store not in {"memory", "redis"}:
        raise RuntimeError("SPECTRA_RATE_LIMIT_STORE must be memory or redis")
    if store == "redis" and not url.startswith(("redis://", "rediss://")):
        raise RuntimeError("Shared rate limits require a Redis REDIS_URL")
    return Limiter(
        key_func=_key_func,
        default_limits=[GLOBAL_RATE_LIMIT],
        headers_enabled=True,
        storage_uri=url if store == "redis" else "memory://",
        storage_options=(
            {"socket_timeout": 2.0, "socket_connect_timeout": 2.0} if store == "redis" else {}
        ),
        key_prefix="spectra:rate",
        in_memory_fallback_enabled=False,
    )


limiter = build_limiter()


# Convenience decorators for each tier. Use them on specific endpoints:
#
#   @router.post("/login")
#   @login_limit
#   async def login(...):
#       ...
#
# The order matters — slowapi's decorator must be the closest wrapper
# to the endpoint function.

login_limit = limiter.limit(LOGIN_RATE_LIMIT)
callback_limit = limiter.limit(CALLBACK_RATE_LIMIT)
heavy_limit = limiter.limit(HEAVY_RATE_LIMIT)


# Custom 429 handler that includes a Retry-After header and structured
# JSON body. slowapi's default handler is fine, but we want JSON output
# consistent with the rest of the API surface.
async def rate_limit_exception_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return a structured 429 response."""
    return JSONResponse(
        status_code=429,
        content={
            "detail": "Rate limit exceeded",
            "limit": str(exc.detail) if hasattr(exc, "detail") else None,
            "retry_after_seconds": getattr(exc, "retry_after", None),
        },
        headers={"Retry-After": str(getattr(exc, "retry_after", 60))},
    )

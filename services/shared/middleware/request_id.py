"""Request-ID middleware — Session 4.2.

Reads the inbound `X-Request-ID` header (preserves caller-supplied IDs
for distributed tracing) or generates a new UUID4. Echoes the same ID
on the response. Stores it in a contextvar that structlog reads, so
every log line emitted during the request handler has `request_id`
bound automatically — no per-handler boilerplate.

Why a contextvar instead of starlette's `request.state`:
    contextvars work across async tasks (asyncio.gather, BackgroundTasks),
    while request.state only works inside the request handler frame.
    structlog binds at log-call time and reads the contextvar.

Usage:
    from services.shared.middleware import RequestIDMiddleware
    app.add_middleware(RequestIDMiddleware)

To access the current request_id in code:
    from services.shared.middleware.request_id import get_request_id
    rid = get_request_id()
"""

from __future__ import annotations

import contextvars
import uuid
from typing import Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


# Contextvar set by the middleware, read by structlog and any code that
# wants to log the request_id. Default empty string so log binders that
# always include it don't crash on out-of-request log calls.
_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default=""
)

REQUEST_ID_HEADER = "X-Request-ID"


def get_request_id() -> str:
    """Return the request_id for the current async context, or '' if
    we're outside a request (background tasks, startup hooks, etc.)."""
    return _request_id_var.get()


def set_request_id(rid: str) -> None:
    """Set the request_id explicitly. Mostly useful for tests."""
    _request_id_var.set(rid)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Bind a request_id to the request lifecycle.

    The ID is taken from the inbound `X-Request-ID` header if present
    (and non-empty), otherwise generated as a UUID4. It's bound to a
    contextvar so structlog (or any logger configured to read the var)
    automatically includes it on every log line emitted inside the
    handler. The same ID is set on the response header so the caller
    can correlate.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        inbound = request.headers.get(REQUEST_ID_HEADER, "").strip()
        rid = inbound or str(uuid.uuid4())

        token = _request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            _request_id_var.reset(token)

        # Echo back so the caller can correlate. Doing this AFTER the
        # handler finishes is fine — the response object hasn't been
        # serialized yet.
        response.headers[REQUEST_ID_HEADER] = rid
        return response

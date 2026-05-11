"""Browser error sink (Session 7.2).

The web client posts unhandled render errors and network failures here.
The endpoint is intentionally:

  - Unauthenticated. Browser-side error reporting cannot reliably carry
    a fresh JWT when the auth store is the thing that crashed. We trust
    the browser's same-origin policy + CORS allowlist + rate-limit
    middleware to keep this from being a public ingestion endpoint.

  - Schema-permissive. Future frontend code paths may add fields; this
    must never reject a valid report because a Pydantic version mismatch
    invalidated a key. We log everything via the structlog binder so
    Loki/Elastic can index whatever ends up there.

The endpoint always returns 204 No Content — success status carries no
data and we never want a frontend retry loop chasing a non-200.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["client-errors"])


class ClientErrorReport(BaseModel):
    message: str
    stack: Optional[str] = None
    component_stack: Optional[str] = Field(default=None, alias="componentStack")
    url: Optional[str] = None
    user_agent: Optional[str] = Field(default=None, alias="userAgent")
    source: Optional[str] = None
    timestamp: Optional[str] = None

    # Allow population by either alias or attribute name so the frontend's
    # camelCase keys land in the snake_case Python fields cleanly.
    model_config = {"populate_by_name": True, "extra": "allow"}


@router.post(
    "/client-errors",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def submit_client_error(report: ClientErrorReport, request: Request) -> Response:
    # request.client is None when the request comes from an in-process
    # ASGI test client; tolerate that to keep tests happy.
    client_ip = request.client.host if request.client else None

    # structlog binder picks up these fields and emits a single JSON line.
    # The `client_error` event name is what dashboards and alerts grep for.
    payload: dict[str, Any] = {
        "event": "client_error",
        "source": report.source or "unknown",
        "message": report.message,
        "url": report.url,
        "user_agent": report.user_agent,
        "client_ip": client_ip,
        "timestamp": report.timestamp,
    }
    if report.stack:
        payload["stack"] = report.stack
    if report.component_stack:
        payload["component_stack"] = report.component_stack

    # WARN level so the line is loud in default log views but not so
    # loud that a flaky third-party widget pages someone. Phase 5.3's
    # alerts.yml does not currently fire on client_error volume — if
    # it should, that's a Phase 9 alerting decision.
    logger.warning("client_error", extra={"client_error": payload})
    return Response(status_code=status.HTTP_204_NO_CONTENT)

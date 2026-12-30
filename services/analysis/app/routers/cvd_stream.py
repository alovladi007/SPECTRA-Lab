"""Read an authenticated run's recorded events without starting an instrument."""

import asyncio
import logging
from uuid import UUID

from fastapi import HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select, text, tuple_
from starlette.concurrency import run_in_threadpool

from db.base import SessionLocal
from db.deps import get_current_user

from ..models.cvd import CVDRun, CVDTelemetry, RunStatus
from ..schemas.cvd import CVDTelemetrySchema

logger = logging.getLogger(__name__)
PROTOCOL = "spectra.telemetry.v1"
WINDOW = 256
ACTIVE = (RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.PAUSED)


def authorized_page(token: str, run_id: UUID, cursor):
    """Release the scoped transaction and connection before waiting on a client."""
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    with SessionLocal() as db:
        if db.get_bind().dialect.name == "postgresql":
            db.execute(text("SET TRANSACTION READ ONLY"))
        user = get_current_user(credentials=credentials, db=db)
        org = user.organization_id
        state = db.scalar(select(CVDRun.status).where(CVDRun.id == run_id, CVDRun.org_id == org))
        if state is None:
            raise HTTPException(404, "Run not found")
        query = select(CVDTelemetry).where(
            CVDTelemetry.cvd_run_id == run_id, CVDTelemetry.org_id == org
        )
        if cursor:
            query = query.where(tuple_(CVDTelemetry.ts, CVDTelemetry.id) > cursor)
        rows = db.scalars(query.order_by(CVDTelemetry.ts, CVDTelemetry.id).limit(WINDOW)).all()
        points = [CVDTelemetrySchema.model_validate(row).model_dump(mode="json") for row in rows]
        if rows:
            cursor = (rows[-1].ts, rows[-1].id)
        return points, cursor, state in ACTIVE


def stream_credentials(websocket: WebSocket, legacy: str | None):
    offered = websocket.scope.get("subprotocols", [])
    if PROTOCOL in offered:
        # Echo only the public protocol name. Keep the bearer out of URLs.
        encoded = [v.removeprefix("bearer.") for v in offered if v.startswith("bearer.")]
        return encoded[0] if len(encoded) == 1 else None, PROTOCOL
    scheme, _, bearer = websocket.headers.get("authorization", "").partition(" ")
    return (bearer if scheme.lower() == "bearer" else legacy), None


async def stream_recorded(websocket: WebSocket, run_id: UUID, legacy_token: str | None):
    token, protocol = stream_credentials(websocket, legacy_token)
    if not token:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    cursor = None
    accepted = False
    try:
        while True:
            # Reauthenticate each page so revoked sessions and organization
            # changes are observed. No ORM session spans an await.
            rows, cursor, active = await run_in_threadpool(authorized_page, token, run_id, cursor)
            if not accepted:
                await websocket.accept(subprotocol=protocol)
                accepted = True
            for row in rows:
                await websocket.send_json(row)
            if len(rows) == WINDOW:
                continue
            if not active:
                await websocket.close(code=status.WS_1000_NORMAL_CLOSURE)
                return
            # This is a one-way stream. Bound the poll rate even if clients write.
            try:
                incoming = await asyncio.wait_for(websocket.receive(), timeout=2.0)
            except TimeoutError:
                continue
            if incoming["type"] != "websocket.disconnect":
                await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return
    except (WebSocketDisconnect, OSError):
        return
    except HTTPException:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
    except Exception:
        logger.exception("Could not read stored telemetry for run %s", run_id)
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)

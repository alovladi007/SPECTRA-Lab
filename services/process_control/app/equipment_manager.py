"""EquipmentManager — long-lived service that talks to fab tools over HSMS.

Sits on top of the SECS/GEM codec (PR #33), HSMS transport (PR #34),
and GEM message helpers (PR #35). Its job is to be the connection
point between the network of fab tools and the platform's persistence
layer.

Lifecycle
---------
At service start, the manager loads enabled `equipment` rows from the
DB. For each, it opens an HSMS connection (active role) or stands up
a listener (passive role) and binds a handler. The handler loop:

  - Receives S6F11 → parses to CollectionEvent → INSERTs equipment_events
    row → acks with S6F12
  - Receives S5F1 → parses to Alarm → INSERTs or UPDATEs equipment_alarms
    row → acks with S5F2
  - Receives unknown stream/function → logs at INFO, drops

Active-vs-passive
-----------------
- `hsms_role="active"`: manager calls HsmsConnection.connect(host, port).
  Used for older tools that listen for the host to come knocking.
- `hsms_role="passive"`: manager runs HsmsServer.start(host, port).
  Used for modern tools that initiate the connection. The `hsms_host`
  in this case is the platform's bind address (e.g. `0.0.0.0`).

Persistence model
-----------------
The handler writes through a per-call DB session — short-lived,
unbound to the long-running asyncio loop's lifetime. Each S6F11 → one
session.commit(). This keeps the manager simple at the cost of more
round-trips than a batched approach; we'll add batching when traffic
warrants and the bench-mark shows the round-trips dominate.

`organization_id` is denormalized onto every row (taken from the
parent equipment row's organization_id) so the RLS predicate fires
without a join.

What's NOT in this PR
---------------------
- Auto-reconnect on TCP failure / T7 timeout — caller stops and
  restarts the manager today
- Status polling (S1F3 / S1F4) — the codec is in place from PR #35
  but no polling loop wraps it yet
- Host commands to tools (S2F41) — receive-only for v1
- Process program transfer (S7F*)
- HTTP exposure of equipment / events / alarms — next PR
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models.equipment import Equipment, EquipmentAlarm, EquipmentEvent
from .protocols.secs_gem import (
    Alarm,
    CollectionEvent,
    HsmsConnection,
    HsmsConnectionError,
    HsmsServer,
    SecsItemAscii,
    SecsItemBinary,
    SecsItemBoolean,
    SecsItemF4,
    SecsItemF8,
    SecsItemI1,
    SecsItemI2,
    SecsItemI4,
    SecsItemI8,
    SecsItemList,
    SecsItemU1,
    SecsItemU2,
    SecsItemU4,
    SecsItemU8,
    SecsMessage,
    build_s5f2,
    build_s6f12,
    parse_s5f1,
    parse_s6f11,
)

logger = logging.getLogger(__name__)


# Type of the session-factory callable the manager uses to get a fresh
# DB session for each persisted event. Same shape as FastAPI's `get_db`
# but as a context manager: `async with session_factory() as session: ...`.
SessionFactory = Callable[[], "asynccontextmanager"]


# ---------------------------------------------------------------------------
# Helpers — flatten SECS values to JSON-native Python
# ---------------------------------------------------------------------------


def _secs_value_to_json(item: Any) -> Any:
    """Render a SECS-II value as a JSON-native Python value.

    Lists become Python lists, primitives become their scalar/list form,
    binary becomes its base16 hex string (so it round-trips through JSON
    without losing bytes), ASCII becomes Python str.
    """
    if isinstance(item, SecsItemList):
        return [_secs_value_to_json(child) for child in item.items]
    if isinstance(item, SecsItemAscii):
        return item.value
    if isinstance(item, SecsItemBinary):
        return item.value.hex()
    if isinstance(item, SecsItemBoolean):
        return list(item.value) if len(item.value) > 1 else (item.value[0] if item.value else None)
    if isinstance(
        item,
        (
            SecsItemU1,
            SecsItemU2,
            SecsItemU4,
            SecsItemU8,
            SecsItemI1,
            SecsItemI2,
            SecsItemI4,
            SecsItemI8,
            SecsItemF4,
            SecsItemF8,
        ),
    ):
        # Scalar (single-element) → unwrap to a plain number; multi-element
        # → keep as list. Matches the way operators read values in dashboards.
        if not item.value:
            return None
        if len(item.value) == 1:
            return item.value[0]
        return list(item.value)
    # Unknown / raw — return repr so it's at least visible.
    return repr(item)


def _reports_to_json(event: CollectionEvent) -> List[Dict[str, Any]]:
    """Convert a CollectionEvent's reports list to the JSON shape stored
    in equipment_events.reports."""
    return [
        {"rptid": int(rpt.rptid), "values": [_secs_value_to_json(v) for v in rpt.values]}
        for rpt in event.reports
    ]


# ---------------------------------------------------------------------------
# Persistence helpers — short-lived sessions, one commit per message
# ---------------------------------------------------------------------------


def persist_event(
    session: Session,
    *,
    organization_id,
    equipment_id,
    event: CollectionEvent,
) -> EquipmentEvent:
    """Insert one equipment_events row for the given parsed event.

    Returns the inserted row (not committed). Caller commits."""
    row = EquipmentEvent(
        organization_id=organization_id,
        equipment_id=equipment_id,
        dataid=int(event.dataid),
        ceid=int(event.ceid),
        reports=_reports_to_json(event),
        occurred_at=datetime.now(timezone.utc),
    )
    session.add(row)
    return row


def persist_alarm(
    session: Session,
    *,
    organization_id,
    equipment_id,
    alarm: Alarm,
) -> EquipmentAlarm:
    """Insert or update an equipment_alarms row for the given alarm.

    Semantics:
      - Alarm is set (alcd bit 7 = 1) → insert a new row with
        cleared_at NULL.
      - Alarm is cleared (alcd bit 7 = 0) → find the most recent
        un-cleared row for this (equipment_id, alid). If one exists,
        UPDATE its cleared_at; if none exists, INSERT a new row with
        fired_at and cleared_at both = now (so the trail is still
        complete even if we missed the original fire — happens after
        manager restarts).

    Caller commits."""
    now = datetime.now(timezone.utc)
    if alarm.is_set:
        row = EquipmentAlarm(
            organization_id=organization_id,
            equipment_id=equipment_id,
            alid=int(alarm.alid),
            alcd=int(alarm.alcd),
            severity=int(alarm.severity),
            altx=alarm.altx,
            fired_at=now,
            cleared_at=None,
        )
        session.add(row)
        return row

    # Alarm cleared — look for the matching active row.
    existing = (
        session.query(EquipmentAlarm)
        .filter(
            EquipmentAlarm.equipment_id == equipment_id,
            EquipmentAlarm.alid == int(alarm.alid),
            EquipmentAlarm.cleared_at.is_(None),
        )
        .order_by(EquipmentAlarm.fired_at.desc())
        .first()
    )
    if existing is not None:
        existing.cleared_at = now
        existing.alcd = int(alarm.alcd)  # store the cleared alcd for the record
        return existing

    # No prior fire on record (manager restart, missed event, etc.).
    # Insert a "phantom" row so the audit trail still shows the clear.
    row = EquipmentAlarm(
        organization_id=organization_id,
        equipment_id=equipment_id,
        alid=int(alarm.alid),
        alcd=int(alarm.alcd),
        severity=int(alarm.severity),
        altx=alarm.altx,
        fired_at=now,
        cleared_at=now,
    )
    session.add(row)
    return row


# ---------------------------------------------------------------------------
# Equipment handler — one async task per connected tool
# ---------------------------------------------------------------------------


async def equipment_handler(
    conn: HsmsConnection,
    *,
    equipment_id,
    organization_id,
    session_factory: Callable[[], Session],
) -> None:
    """Long-running message-receive loop for one connected fab tool.

    Reads data messages off the HSMS connection until the link goes
    down, dispatches each one to the appropriate persistence path,
    and sends the matching ack. Logs unhandled stream/function pairs
    at INFO but doesn't crash — fab tools sometimes emit messages
    outside our covered set, and missing one shouldn't take the
    connection down.

    `session_factory` is a callable that returns a fresh SQLAlchemy
    Session synchronously. The manager opens one per message; this
    keeps each commit small and avoids long-lived transactions
    holding row locks across slow message processing.
    """
    while True:
        try:
            msg = await conn.recv_data_message()
        except HsmsConnectionError:
            logger.info("equipment_handler: connection closed for equipment_id=%s", equipment_id)
            return
        except Exception:  # noqa: BLE001
            logger.exception("equipment_handler: recv crashed for equipment_id=%s", equipment_id)
            return

        try:
            await _dispatch_message(
                conn,
                msg,
                equipment_id=equipment_id,
                organization_id=organization_id,
                session_factory=session_factory,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "equipment_handler: dispatch crashed for S%dF%d on equipment_id=%s",
                msg.stream,
                msg.function,
                equipment_id,
            )


async def _dispatch_message(
    conn: HsmsConnection,
    msg: SecsMessage,
    *,
    equipment_id,
    organization_id,
    session_factory: Callable[[], Session],
) -> None:
    """One message → one persisted row + one ack (where applicable)."""
    if msg.stream == 6 and msg.function == 11:
        # Collection event — persist + ack.
        event = parse_s6f11(msg)
        session = session_factory()
        try:
            persist_event(
                session,
                organization_id=organization_id,
                equipment_id=equipment_id,
                event=event,
            )
            session.commit()
        except Exception:  # noqa: BLE001
            session.rollback()
            raise
        finally:
            session.close()
        if msg.reply_expected:
            ack = build_s6f12(ackc6=0, system_bytes=msg.system_bytes)
            await conn.send_data(ack, system_bytes=msg.system_bytes)
        return

    if msg.stream == 5 and msg.function == 1:
        # Alarm — persist + ack.
        alarm = parse_s5f1(msg)
        session = session_factory()
        try:
            persist_alarm(
                session,
                organization_id=organization_id,
                equipment_id=equipment_id,
                alarm=alarm,
            )
            session.commit()
        except Exception:  # noqa: BLE001
            session.rollback()
            raise
        finally:
            session.close()
        if msg.reply_expected:
            ack = build_s5f2(ackc5=0, system_bytes=msg.system_bytes)
            await conn.send_data(ack, system_bytes=msg.system_bytes)
        return

    logger.info(
        "equipment_handler: unhandled S%dF%d on equipment_id=%s — dropping",
        msg.stream,
        msg.function,
        equipment_id,
    )


# ---------------------------------------------------------------------------
# EquipmentManager — opens / closes connections for the enabled equipment set
# ---------------------------------------------------------------------------


class EquipmentManager:
    """Long-lived async service.

    Starts one HSMS connection per enabled `equipment` row. Each
    connection runs its own equipment_handler task. `stop()` closes
    all connections + servers cleanly.

    Doesn't auto-reconnect — if a connection drops, the corresponding
    handler returns and the link stays down until the next manager
    restart. Auto-reconnect with T5 backoff is a future enhancement.
    """

    def __init__(
        self,
        equipment: List[Equipment],
        session_factory: Callable[[], Session],
    ) -> None:
        self._equipment = [e for e in equipment if e.enabled]
        self._session_factory = session_factory
        self._connections: Dict[Any, HsmsConnection] = {}
        self._handler_tasks: List[asyncio.Task] = []
        self._passive_servers: List[HsmsServer] = []
        self._started = False

    @classmethod
    def from_db(
        cls,
        session: Session,
        session_factory: Callable[[], Session],
    ) -> "EquipmentManager":
        """Construct from the current `equipment` rows visible to the
        passed-in session (RLS-filtered to one org if a tenant GUC is
        set, all orgs in admin mode)."""
        rows = list(session.execute(select(Equipment).where(Equipment.enabled.is_(True))).scalars())
        return cls(rows, session_factory)

    async def start(self) -> None:
        """Open connections for all enabled equipment + spawn handler tasks."""
        if self._started:
            raise RuntimeError("EquipmentManager already started")
        self._started = True

        for eq in self._equipment:
            try:
                if eq.hsms_role == "active":
                    conn = await HsmsConnection.connect(
                        eq.hsms_host,
                        int(eq.hsms_port),
                        session_id=int(eq.hsms_session_id),
                    )
                    self._connections[eq.id] = conn
                    self._spawn_handler(eq, conn)
                elif eq.hsms_role == "passive":
                    # Passive role: stand up a server that accepts on the
                    # configured host:port. The handler picks up each
                    # accepted connection.
                    server = self._build_passive_server(eq)
                    await server.start(host=eq.hsms_host, port=int(eq.hsms_port))
                    self._passive_servers.append(server)
                else:
                    logger.warning(
                        "EquipmentManager: skipping equipment %s with unknown role %r",
                        eq.name,
                        eq.hsms_role,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "EquipmentManager: failed to start equipment %s: %s",
                    eq.name,
                    exc,
                )

    def _spawn_handler(self, eq: Equipment, conn: HsmsConnection) -> None:
        task = asyncio.create_task(
            equipment_handler(
                conn,
                equipment_id=eq.id,
                organization_id=eq.organization_id,
                session_factory=self._session_factory,
            )
        )
        self._handler_tasks.append(task)

    def _build_passive_server(self, eq: Equipment) -> HsmsServer:
        equipment_id = eq.id
        organization_id = eq.organization_id

        async def handle_accept(conn: HsmsConnection) -> None:
            await equipment_handler(
                conn,
                equipment_id=equipment_id,
                organization_id=organization_id,
                session_factory=self._session_factory,
            )

        return HsmsServer(handle_accept)

    async def stop(self) -> None:
        """Close all connections + servers in parallel."""
        if not self._started:
            return
        self._started = False

        # Cancel handler tasks (each will drain when its conn closes).
        for task in self._handler_tasks:
            if not task.done():
                task.cancel()

        close_coroutines = []
        for conn in self._connections.values():
            close_coroutines.append(conn.close())
        for server in self._passive_servers:
            close_coroutines.append(server.stop())
        if close_coroutines:
            await asyncio.gather(*close_coroutines, return_exceptions=True)

        # Drain handler tasks (give them a moment to observe close + return).
        if self._handler_tasks:
            await asyncio.gather(*self._handler_tasks, return_exceptions=True)

        self._connections.clear()
        self._handler_tasks.clear()
        self._passive_servers.clear()

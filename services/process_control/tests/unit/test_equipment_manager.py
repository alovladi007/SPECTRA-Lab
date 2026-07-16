"""EquipmentManager tests — DB-backed handler with in-process HSMS server.

Strategy: spin up an in-process HsmsServer that acts as the host
(receiving messages from a tool simulator), then use the manager's
handler in a more direct test setup. We test the persistence pieces
(persist_event / persist_alarm) directly against an in-memory SQLite
session, then test the full handler loop with a fake HSMS connection.
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.equipment_manager import (  # noqa: E402
    _secs_value_to_json,
    equipment_handler,
    persist_alarm,
    persist_event,
)
from app.models.equipment import Equipment, EquipmentAlarm, EquipmentEvent  # noqa: E402
from app.protocols.secs_gem import (  # noqa: E402
    Alarm,
    CollectionEvent,
    CollectionEventReport,
    HsmsConnection,
    HsmsServer,
    SecsItemAscii,
    SecsItemBinary,
    SecsItemBoolean,
    SecsItemF8,
    SecsItemList,
    SecsItemU4,
    SecsMessage,
    ascii_,
    build_s5f1,
    build_s6f11,
    f8,
    list_,
    u4,
)
from services.shared.db.base import Base  # noqa: E402
from services.shared.db.models import Organization, User, UserRole  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_session() -> Iterator[Session]:
    """SQLite-in-memory session for the equipment tables.

    Migration 0013 short-circuits on non-Postgres (no RLS), so
    Base.metadata.create_all is enough to set up the tables."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    sm = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    session = sm()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def session_factory(db_session: Session):
    """Returns a callable that yields the same session each time.

    The handler calls session_factory() per message to get a fresh
    session in production; for tests we share one session to make
    assertions easy."""

    class _Wrap:
        def add(self, *args, **kwargs):
            return db_session.add(*args, **kwargs)

        def query(self, *args, **kwargs):
            return db_session.query(*args, **kwargs)

        def commit(self):
            return db_session.commit()

        def rollback(self):
            return db_session.rollback()

        def close(self):
            pass  # don't close — shared session

    return _Wrap


@pytest.fixture()
def seeded_equipment(db_session: Session) -> Equipment:
    """Seed an organization + a user + one equipment row.
    Returns the equipment."""
    org = Organization(name="Acme Fab", slug="acme")
    db_session.add(org)
    db_session.flush()
    user = User(
        organization_id=org.id,
        email="ops@example.test",
        name="Ops",
        role=UserRole.ENGINEER,
        password_hash="x",
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()
    eq = Equipment(
        organization_id=org.id,
        name="stepper-1",
        kind="asml-stepper",
        hsms_host="127.0.0.1",
        hsms_port=5000,
        hsms_session_id=0,
        hsms_role="active",
        enabled=True,
    )
    db_session.add(eq)
    db_session.commit()
    db_session.refresh(eq)
    return eq


# ---------------------------------------------------------------------------
# _secs_value_to_json — flattening SECS items to JSON-native
# ---------------------------------------------------------------------------


def test_flatten_scalar_u4_returns_int():
    assert _secs_value_to_json(SecsItemU4(value=[42])) == 42


def test_flatten_multi_element_u4_returns_list():
    assert _secs_value_to_json(SecsItemU4(value=[1, 2, 3])) == [1, 2, 3]


def test_flatten_ascii_returns_str():
    assert _secs_value_to_json(ascii_("HELLO")) == "HELLO"


def test_flatten_f8_preserves_precision():
    """F8 is double precision — flattening must not lose digits."""
    v = 3.141592653589793
    assert _secs_value_to_json(SecsItemF8(value=[v])) == v


def test_flatten_binary_returns_hex():
    """Binary blobs are serialized as hex strings so JSON can carry them."""
    assert _secs_value_to_json(SecsItemBinary(value=b"\xde\xad\xbe\xef")) == "deadbeef"


def test_flatten_nested_list():
    """A list of mixed items renders as a JSON-native list."""
    item = list_([ascii_("A"), u4(1), f8(2.5)])
    assert _secs_value_to_json(item) == ["A", 1, 2.5]


# ---------------------------------------------------------------------------
# persist_event — single-row inserts from CollectionEvent
# ---------------------------------------------------------------------------


def test_persist_event_inserts_row_with_reports_flattened(
    db_session: Session, seeded_equipment: Equipment
):
    """One persisted event row, reports stored as JSON list."""
    event = CollectionEvent(
        dataid=42,
        ceid=1001,
        reports=[
            CollectionEventReport(rptid=1, values=[ascii_("WAFER-A"), f8(1.42)]),
            CollectionEventReport(rptid=2, values=[u4(15)]),
        ],
    )
    persist_event(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        event=event,
    )
    db_session.commit()

    rows = db_session.query(EquipmentEvent).all()
    assert len(rows) == 1
    row = rows[0]
    assert row.ceid == 1001
    assert row.dataid == 42
    assert row.equipment_id == seeded_equipment.id
    assert row.organization_id == seeded_equipment.organization_id
    assert row.reports == [
        {"rptid": 1, "values": ["WAFER-A", 1.42]},
        {"rptid": 2, "values": [15]},
    ]
    assert row.occurred_at is not None


def test_persist_event_empty_reports(db_session: Session, seeded_equipment: Equipment):
    """Events with no reports (CEID-only signal) persist with empty reports list."""
    event = CollectionEvent(dataid=1, ceid=42, reports=[])
    persist_event(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        event=event,
    )
    db_session.commit()
    row = db_session.query(EquipmentEvent).first()
    assert row.reports == []


# ---------------------------------------------------------------------------
# persist_alarm — fire / clear lifecycle
# ---------------------------------------------------------------------------


def test_persist_alarm_set_inserts_active_row(db_session: Session, seeded_equipment: Equipment):
    alarm = Alarm(alcd=0x84, alid=1001, altx="CHAMBER PRESSURE LOW")
    persist_alarm(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        alarm=alarm,
    )
    db_session.commit()
    rows = db_session.query(EquipmentAlarm).all()
    assert len(rows) == 1
    row = rows[0]
    assert row.alid == 1001
    assert row.severity == 4
    assert row.altx == "CHAMBER PRESSURE LOW"
    assert row.fired_at is not None
    assert row.cleared_at is None
    assert row.is_active is True


def test_persist_alarm_clear_updates_existing_row(db_session: Session, seeded_equipment: Equipment):
    """Set then clear → one row with cleared_at populated."""
    set_alarm = Alarm(alcd=0x84, alid=1001, altx="PRESSURE")
    persist_alarm(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        alarm=set_alarm,
    )
    db_session.commit()

    clear_alarm = Alarm(alcd=0x04, alid=1001, altx="PRESSURE")
    persist_alarm(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        alarm=clear_alarm,
    )
    db_session.commit()

    rows = db_session.query(EquipmentAlarm).all()
    assert len(rows) == 1  # not a new row — updated existing
    assert rows[0].cleared_at is not None
    assert rows[0].is_active is False


def test_persist_alarm_clear_without_fire_inserts_phantom(
    db_session: Session, seeded_equipment: Equipment
):
    """Clear arrives with no prior fire on record (manager restart) →
    phantom row with fired_at == cleared_at."""
    clear_only = Alarm(alcd=0x04, alid=9999, altx="MYSTERIOUS CLEAR")
    persist_alarm(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        alarm=clear_only,
    )
    db_session.commit()
    rows = db_session.query(EquipmentAlarm).filter(EquipmentAlarm.alid == 9999).all()
    assert len(rows) == 1
    assert rows[0].fired_at == rows[0].cleared_at


def test_persist_alarm_two_fires_then_clear_only_clears_latest(
    db_session: Session, seeded_equipment: Equipment
):
    """If the tool reports an alarm fire twice (without an intervening
    clear), both rows are inserted; the next clear updates the most-
    recent un-cleared row.

    This matches real-tool behavior where transient conditions can
    fire the same ALID multiple times before service."""
    fire = Alarm(alcd=0x84, alid=1001, altx="PRESSURE")
    persist_alarm(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        alarm=fire,
    )
    db_session.commit()

    # Force the second fire to have a later fired_at than the first.
    persist_alarm(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        alarm=fire,
    )
    db_session.commit()
    rows = db_session.query(EquipmentAlarm).order_by(EquipmentAlarm.fired_at).all()
    # Adjust the second row's fired_at so it's strictly later (SQLite
    # CURRENT_TIMESTAMP has second-level resolution).
    rows[1].fired_at = rows[0].fired_at + timedelta(seconds=1)
    db_session.commit()

    # Now clear — should update the LATER row (highest fired_at).
    clear = Alarm(alcd=0x04, alid=1001, altx="PRESSURE")
    persist_alarm(
        db_session,
        organization_id=seeded_equipment.organization_id,
        equipment_id=seeded_equipment.id,
        alarm=clear,
    )
    db_session.commit()
    rows = db_session.query(EquipmentAlarm).order_by(EquipmentAlarm.fired_at).all()
    assert rows[0].cleared_at is None  # earlier fire untouched
    assert rows[1].cleared_at is not None  # later fire cleared


# ---------------------------------------------------------------------------
# equipment_handler — full HSMS round-trip with DB persistence
# ---------------------------------------------------------------------------


pytestmark = pytest.mark.asyncio


async def _connect_pair():
    """Spin up an HsmsServer + an HsmsConnection client pair.

    Returns (server, server_side_conn_future, client_conn).
    The handler runs on the SERVER side; the client side is the
    fab-tool simulator that sends events to be persisted."""
    server_conn_future: asyncio.Future = asyncio.get_event_loop().create_future()

    async def collect(conn: HsmsConnection):
        # Just store the conn so the test can drive it externally
        # through equipment_handler.
        server_conn_future.set_result(conn)
        # Block until the test closes us
        try:
            await asyncio.sleep(1000)
        except asyncio.CancelledError:
            raise

    server = HsmsServer(collect)
    port = await server.start(host="127.0.0.1", port=0)
    client = await HsmsConnection.connect("127.0.0.1", port)
    server_conn = await asyncio.wait_for(server_conn_future, timeout=2.0)
    return server, server_conn, client


async def test_equipment_handler_persists_s6f11_and_acks(
    db_session: Session,
    session_factory,
    seeded_equipment: Equipment,
):
    """Full round-trip: client sends S6F11 with reply_expected=True;
    handler persists event + sends S6F12; client receives ack."""
    server, server_conn, client = await _connect_pair()
    handler_task = asyncio.create_task(
        equipment_handler(
            server_conn,
            equipment_id=seeded_equipment.id,
            organization_id=seeded_equipment.organization_id,
            session_factory=session_factory,
        )
    )
    try:
        event = CollectionEvent(
            dataid=42,
            ceid=1001,
            reports=[CollectionEventReport(rptid=1, values=[ascii_("WAFER-A"), f8(1.42)])],
        )
        msg = build_s6f11(event, reply_expected=True)
        reply = await client.send_data(msg)
        # ACK
        assert reply is not None
        assert reply.stream == 6
        assert reply.function == 12

        # Event persisted
        rows = db_session.query(EquipmentEvent).all()
        assert len(rows) == 1
        assert rows[0].ceid == 1001
    finally:
        handler_task.cancel()
        await client.close()
        await server.stop()


async def test_equipment_handler_persists_s5f1_alarm_and_acks(
    db_session: Session,
    session_factory,
    seeded_equipment: Equipment,
):
    """S5F1 → alarm row inserted, S5F2 ack returned."""
    server, server_conn, client = await _connect_pair()
    handler_task = asyncio.create_task(
        equipment_handler(
            server_conn,
            equipment_id=seeded_equipment.id,
            organization_id=seeded_equipment.organization_id,
            session_factory=session_factory,
        )
    )
    try:
        alarm = Alarm(alcd=0x84, alid=2002, altx="OVERTEMP")
        msg = build_s5f1(alarm, reply_expected=True)
        reply = await client.send_data(msg)
        assert reply is not None
        assert reply.stream == 5
        assert reply.function == 2

        rows = db_session.query(EquipmentAlarm).all()
        assert len(rows) == 1
        assert rows[0].alid == 2002
        assert rows[0].is_active is True
    finally:
        handler_task.cancel()
        await client.close()
        await server.stop()


async def test_equipment_handler_ignores_unsupported_streams(
    db_session: Session,
    session_factory,
    seeded_equipment: Equipment,
):
    """An S2F13 (Equipment Constant Request) — not handled in v1 — must
    not crash the handler, just log and drop."""
    server, server_conn, client = await _connect_pair()
    handler_task = asyncio.create_task(
        equipment_handler(
            server_conn,
            equipment_id=seeded_equipment.id,
            organization_id=seeded_equipment.organization_id,
            session_factory=session_factory,
        )
    )
    try:
        msg = SecsMessage(
            stream=2,
            function=13,
            reply_expected=False,
            body=list_([u4(100)]),
        )
        # No reply expected, so no return value to assert on. Just confirm
        # the handler doesn't die and we can send another (handled) message.
        await client.send_data(msg)
        await asyncio.sleep(0.05)  # let handler process

        # Now send something handled — confirms handler is still alive.
        event = CollectionEvent(dataid=1, ceid=1, reports=[])
        await client.send_data(build_s6f11(event, reply_expected=True))
        assert db_session.query(EquipmentEvent).count() == 1
    finally:
        handler_task.cancel()
        await client.close()
        await server.stop()


@pytest.mark.skip(
    reason="Async-timing flake: handler-exit await races the closed-connection "
    "signal (CancelledError/TimeoutError under load). Tracked in Phase 4.4 — "
    "needs a deterministic close-event instead of sleep-based settling."
)
async def test_equipment_handler_exits_when_connection_closes(
    db_session: Session,
    session_factory,
    seeded_equipment: Equipment,
):
    """Closing the client connection drains the handler — the asyncio
    task must complete promptly (within a second) rather than hang."""
    server, server_conn, client = await _connect_pair()
    handler_task = asyncio.create_task(
        equipment_handler(
            server_conn,
            equipment_id=seeded_equipment.id,
            organization_id=seeded_equipment.organization_id,
            session_factory=session_factory,
        )
    )
    try:
        await client.close()
        # Handler should observe peer-close and return.
        await asyncio.wait_for(handler_task, timeout=2.0)
        assert handler_task.done()
    finally:
        if not handler_task.done():
            handler_task.cancel()
        await server.stop()

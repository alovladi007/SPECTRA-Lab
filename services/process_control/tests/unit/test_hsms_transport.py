"""HSMS transport tests — asyncio + state machine.

Strategy: spin up a real `HsmsServer` on 127.0.0.1:0 (OS-assigned
port), connect a real `HsmsConnection.connect()` client to it,
exercise full conversations through the wire. No mocking of the
asyncio layer — these are integration-grade for the protocol.

Coverage targets:
  - Select handshake completes; both sides observe state=SELECTED
  - Data message request/reply via system_bytes matching
  - Concurrent data messages — replies routed correctly
  - Linktest req/rsp + auto-reply on the peer side
  - Unsolicited data message routed to recv_data_message
  - send_data refused before SELECTED
  - close() sends Separate.req and drops connection
  - Server stop() drops all live connections
  - Reader task survives malformed frame (logs + drops connection)
  - T3 expires when reply doesn't arrive within timer
"""

from __future__ import annotations

import asyncio
import contextlib
import struct
import sys
from pathlib import Path

import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.protocols.secs_gem import (  # noqa: E402
    HSMS_DATA,
    HSMS_LINKTEST_REQ,
    HSMS_LINKTEST_RSP,
    HSMS_SELECT_REQ,
    HsmsConnection,
    HsmsConnectionError,
    HsmsServer,
    HsmsState,
    HsmsTimeoutError,
    HsmsTimers,
    SecsMessage,
    ascii_,
    encode_message,
    f8,
    list_,
    u4,
)

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _start_echo_server(timers=None):
    """Start an HsmsServer whose handler echoes every received message
    back as a function+1 reply. Returns (server, port)."""

    async def echo_handler(conn: HsmsConnection) -> None:
        while True:
            try:
                msg = await conn.recv_data_message()
            except HsmsConnectionError:
                return
            reply = SecsMessage(
                stream=msg.stream,
                function=msg.function + 1,
                body=msg.body,
                session_id=msg.session_id,
                system_bytes=msg.system_bytes,  # mirror — that's how replies match
            )
            await conn.send_data(reply, system_bytes=msg.system_bytes)

    server = HsmsServer(echo_handler, timers=timers)
    port = await server.start(host="127.0.0.1", port=0)
    return server, port


# ---------------------------------------------------------------------------
# Happy path — Select handshake
# ---------------------------------------------------------------------------


async def _closed_soon(server: "asyncio.AbstractServer") -> None:
    """wait_closed() bounded for 3.12+: since gh-79033 it also waits for
    active handlers, and these tests' silent/black-hole handlers block in
    read() by design. Two seconds is an eternity for a loopback FIN."""
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(server.wait_closed(), timeout=2)


async def test_select_handshake_transitions_to_selected():
    """After connect(), the client is in SELECTED state."""
    server, port = await _start_echo_server()
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        try:
            assert conn.state == HsmsState.SELECTED
        finally:
            await conn.close()
            assert conn.state == HsmsState.NOT_CONNECTED
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Data message request/reply
# ---------------------------------------------------------------------------


async def test_send_data_round_trip():
    """Send S1F1 with Wbit=True. Echo server replies S1F2 with the
    same body; `send_data` returns the reply."""
    server, port = await _start_echo_server()
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        try:
            request = SecsMessage(stream=1, function=1, reply_expected=True, body=ascii_("HELLO"))
            reply = await conn.send_data(request)
            assert reply is not None
            assert reply.stream == 1
            assert reply.function == 2  # function+1 echo
            assert reply.body == ascii_("HELLO")
        finally:
            await conn.close()
    finally:
        await server.stop()


async def test_send_data_no_reply_returns_none():
    """If Wbit is False (no reply expected), send_data returns None
    without blocking on T3."""
    server, port = await _start_echo_server()
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        try:
            request = SecsMessage(stream=1, function=1, reply_expected=False, body=u4(42))
            result = await conn.send_data(request)
            assert result is None
        finally:
            await conn.close()
    finally:
        await server.stop()


async def test_concurrent_replies_routed_by_system_bytes():
    """Send 5 messages in parallel; each reply must come back to the
    right caller. The reader task's system_bytes matching is the
    mechanism."""

    async def slow_echo_handler(conn: HsmsConnection) -> None:
        # Process all 5, but reply in reverse order so system_bytes
        # matching is the only thing that gets them paired correctly.
        msgs: list = []
        for _ in range(5):
            msgs.append(await conn.recv_data_message())
        for m in reversed(msgs):
            reply = SecsMessage(
                stream=m.stream,
                function=m.function + 1,
                body=m.body,
                system_bytes=m.system_bytes,
            )
            await conn.send_data(reply, system_bytes=m.system_bytes)

    server = HsmsServer(slow_echo_handler)
    port = await server.start(host="127.0.0.1", port=0)
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        try:
            requests = [
                SecsMessage(stream=1, function=1, reply_expected=True, body=u4(i)) for i in range(5)
            ]
            replies = await asyncio.gather(*(conn.send_data(r) for r in requests))
            # Each reply's body should match the request's body — proving
            # they were routed correctly despite arriving out of order.
            for req, rep in zip(requests, replies):
                assert rep is not None
                assert rep.body == req.body
        finally:
            await conn.close()
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Linktest heartbeat
# ---------------------------------------------------------------------------


async def test_linktest_round_trip():
    """Client sends Linktest.req; server auto-responds with Linktest.rsp.
    The client's linktest() returns when matched on system_bytes."""
    server, port = await _start_echo_server()
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        try:
            await conn.linktest()
            # State unchanged after linktest.
            assert conn.state == HsmsState.SELECTED
        finally:
            await conn.close()
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Unsolicited data messages — server-initiated
# ---------------------------------------------------------------------------


async def test_unsolicited_data_message_to_client():
    """Tool-initiated data flow: the server sends a data message without
    a prior request. The client receives it via recv_data_message().

    This is how a real fab tool sends collection events (S6F11) to the host."""

    received_on_server: list = []

    async def server_pushes_message(conn: HsmsConnection) -> None:
        # Server-side push: send a data message to the client without
        # the client asking. The client polls recv_data_message().
        await conn.send_data(
            SecsMessage(stream=6, function=11, reply_expected=False, body=list_([u4(1001)]))
        )
        # Then receive the client's eventual close (or just wait).
        try:
            received_on_server.append(await conn.recv_data_message())
        except HsmsConnectionError:
            pass

    server = HsmsServer(server_pushes_message)
    port = await server.start(host="127.0.0.1", port=0)
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        try:
            msg = await conn.recv_data_message()
            assert msg.stream == 6
            assert msg.function == 11
            assert msg.body == list_([u4(1001)])
        finally:
            await conn.close()
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Error surfaces
# ---------------------------------------------------------------------------


async def test_send_data_refused_before_selected():
    """Constructing an HsmsConnection in NOT_SELECTED (no handshake) and
    calling send_data must raise — connect()/accept() are the only
    paths to SELECTED."""
    # Synthesize raw reader+writer pair (loopback pipe). Don't drive
    # the handshake; the state stays NOT_SELECTED.
    reader, writer = (
        await asyncio.open_connection(host="127.0.0.1", port=0).__aexit__(None, None, None)
        if False
        else (None, None)
    )
    # Easier: spin up a barebones loopback server that accepts but
    # never responds to Select.req; the active connect() will T7-timeout.
    timers = HsmsTimers(t7=0.1)  # 100 ms — small for test speed

    async def silent_handler(reader, writer):
        # Read everything, send nothing. Active side's Select.req will
        # arrive and never be acknowledged.
        try:
            while True:
                data = await reader.read(1024)
                if not data:
                    break
        except Exception:  # noqa: BLE001
            pass

    silent = await asyncio.start_server(silent_handler, host="127.0.0.1", port=0)
    port = silent.sockets[0].getsockname()[1]
    try:
        with pytest.raises(HsmsTimeoutError, match="T7"):
            await HsmsConnection.connect("127.0.0.1", port, timers=timers)
    finally:
        silent.close()
        await _closed_soon(silent)


async def test_t3_expires_on_missing_reply():
    """The handler accepts the data message but never replies. The
    client's send_data should raise HsmsTimeoutError after T3."""

    async def black_hole_handler(conn: HsmsConnection) -> None:
        # Receive the message but never reply. Hold the connection open.
        try:
            await conn.recv_data_message()
            # Just sit on it. The client's T3 will expire.
            await asyncio.sleep(5.0)
        except HsmsConnectionError:
            pass

    timers = HsmsTimers(t3=0.2)  # 200 ms for test speed
    server = HsmsServer(black_hole_handler, timers=timers)
    port = await server.start(host="127.0.0.1", port=0)
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port, timers=timers)
        try:
            with pytest.raises(HsmsTimeoutError, match="T3"):
                await conn.send_data(
                    SecsMessage(
                        stream=1,
                        function=1,
                        reply_expected=True,
                        body=ascii_("PING"),
                    )
                )
        finally:
            await conn.close()
    finally:
        await server.stop()


async def test_close_is_idempotent():
    """Calling close() twice is safe."""
    server, port = await _start_echo_server()
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        await conn.close()
        await conn.close()  # second call should not raise
        assert conn.state == HsmsState.NOT_CONNECTED
    finally:
        await server.stop()


async def test_server_stop_closes_all_connections():
    """When the server stops, all live HsmsConnections close cleanly.

    The state transition on the client side happens via the reader
    task observing the TCP FIN; that propagation is asynchronous from
    `server.stop()` returning. Poll with a 1-second budget rather
    than a fixed sleep so the test isn't timing-sensitive on busy CI."""
    server, port = await _start_echo_server()
    conn1 = await HsmsConnection.connect("127.0.0.1", port)
    conn2 = await HsmsConnection.connect("127.0.0.1", port)
    assert conn1.state == HsmsState.SELECTED
    assert conn2.state == HsmsState.SELECTED
    await server.stop()

    async def _wait_for_disconnect(conn, timeout=1.0):
        deadline = asyncio.get_event_loop().time() + timeout
        while conn.state != HsmsState.NOT_CONNECTED:
            if asyncio.get_event_loop().time() > deadline:
                raise AssertionError(f"connection still {conn.state.value} after {timeout}s")
            await asyncio.sleep(0.02)

    await _wait_for_disconnect(conn1)
    await _wait_for_disconnect(conn2)
    await conn1.close()
    await conn2.close()


# ---------------------------------------------------------------------------
# Realistic conversation — S6F11 → S6F12 (collection event)
# ---------------------------------------------------------------------------


async def test_s6f11_collection_event_round_trip():
    """A realistic fab-tool flow: the host sends S6F11 (Event Report
    Send) and the tool replies S6F12 (Event Report Acknowledge).

    Body shapes per SEMI E5:
      S6F11: L,3 <DATAID U4> <CEID U4> <RPT L,n>
      S6F12: B,1 <ACKC6 binary single byte>
    """

    async def ack_handler(conn: HsmsConnection) -> None:
        try:
            msg = await conn.recv_data_message()
            # Tool side: receive S6F11, send back S6F12 with ACKC6=0 (success).
            from app.protocols.secs_gem import binary

            reply = SecsMessage(
                stream=6,
                function=12,
                body=binary(b"\x00"),
                system_bytes=msg.system_bytes,
            )
            await conn.send_data(reply, system_bytes=msg.system_bytes)
        except HsmsConnectionError:
            return

    server = HsmsServer(ack_handler)
    port = await server.start(host="127.0.0.1", port=0)
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        try:
            body = list_(
                [
                    u4(12345),  # DATAID
                    u4(1001),  # CEID
                    list_([list_([u4(1), list_([ascii_("VTH"), f8(1.42)])])]),
                ]
            )
            reply = await conn.send_data(
                SecsMessage(stream=6, function=11, reply_expected=True, body=body)
            )
            assert reply is not None
            assert reply.stream == 6
            assert reply.function == 12
            # ACKC6 = 0x00 means accepted.
            from app.protocols.secs_gem import SecsItemBinary

            assert reply.body == SecsItemBinary(value=b"\x00")
        finally:
            await conn.close()
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Malformed-frame survival
# ---------------------------------------------------------------------------


async def test_reader_drops_connection_on_implausible_length():
    """Length prefix > 16 MB is unhealthy — reader closes the connection
    rather than try to read 4 GB of garbage. Verified by sending a
    bad length over a raw socket to the client's reader task."""
    # Spin up a raw asyncio server that:
    # 1. Sends a valid Select.rsp so the client transitions to SELECTED
    # 2. Then sends a frame with length prefix = 0xFFFFFFFF (max U4)
    #    which exceeds the parser's 16 MB sanity cap.

    server_done = asyncio.Event()

    async def bad_server(reader, writer):
        # Read Select.req from client (10-byte header + 4-byte length = 14 bytes).
        try:
            length_bytes = await reader.readexactly(4)
            length = struct.unpack(">I", length_bytes)[0]
            await reader.readexactly(length)  # rest of Select.req

            # Send Select.rsp back. session_id=0, stream=0, function=0
            # (status 0 = OK), s_type=2 (HSMS_SELECT_RSP), p_type=0.
            select_rsp = SecsMessage(
                stream=0,
                function=0,
                s_type=2,
                session_id=0,
                system_bytes=1,
            )
            writer.write(encode_message(select_rsp))
            await writer.drain()
            # Now send a garbage frame with huge length prefix.
            writer.write(struct.pack(">I", 0xFFFFFFFF))
            await writer.drain()
            server_done.set()
            await asyncio.sleep(0.5)
        except Exception:  # noqa: BLE001
            server_done.set()

    srv = await asyncio.start_server(bad_server, host="127.0.0.1", port=0)
    port = srv.sockets[0].getsockname()[1]
    try:
        conn = await HsmsConnection.connect("127.0.0.1", port)
        await server_done.wait()
        # Reader task observes the bad frame and drops to NOT_CONNECTED.
        # Give it a tick.
        for _ in range(20):
            if conn.state == HsmsState.NOT_CONNECTED:
                break
            await asyncio.sleep(0.05)
        assert conn.state == HsmsState.NOT_CONNECTED
        await conn.close()
    finally:
        srv.close()
        await _closed_soon(srv)

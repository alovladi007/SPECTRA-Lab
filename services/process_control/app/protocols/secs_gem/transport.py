"""HSMS TCP transport — asyncio connection + state machine.

Sits between the SECS-II codec (the bytes layer, in messages.py) and
whatever drives the conversation (the GEM state model + HTTP layers,
landing in follow-up PRs). Implements:

  - Active (host-initiated) and passive (tool-initiated) link setup
  - The three-state HSMS state machine (NOT_CONNECTED / NOT_SELECTED /
    SELECTED) per SEMI E37
  - T3/T6/T7 timers with `HsmsTimeoutError` on expiry
  - Auto-reply to Linktest.req (no application involvement needed)
  - Auto-reply to Select.req (passive side; transitions to SELECTED)
  - Request/reply matching on `system_bytes` so concurrent data
    messages can be in flight without conflict
  - Background reader task that multiplexes the inbound frame stream
    into a data-message queue + per-request reply futures

What's NOT in this PR
---------------------
- Auto-reconnect with T5 retry pacing — caller decides when to reconnect.
- Linktest heartbeat task — caller can poll `linktest()` on a timer.
  Auto-heartbeat lands in the next PR once we have application
  context for the cadence.
- Reject.req handling — we ignore Reject.req from the peer with a log
  line; data messages bound for unsupported streams get a 502-style
  surfacing in the future GEM layer.
- TLS / authentication — modern HSMS-SS over TLS exists; production
  deployments often air-gap the fab-tool network instead.

The reader task
---------------
Every HsmsConnection owns one background `asyncio.Task` reading frames
from the socket. Each inbound frame is routed by its s_type:

  HSMS_DATA           → if `system_bytes` matches an outstanding
                        send_data(reply_expected=True), fulfill the
                        future. Otherwise push to `_data_queue` for
                        the application's recv_data_message() loop.
  HSMS_LINKTEST_REQ   → auto-send Linktest.rsp with mirrored system_bytes
  HSMS_LINKTEST_RSP   → fulfill the outstanding linktest() future
  HSMS_SELECT_REQ     → auto-send Select.rsp(status=0), transition to SELECTED
  HSMS_SELECT_RSP     → fulfill the outstanding select() future, transition to SELECTED
  HSMS_SEPARATE_REQ   → transition to NOT_CONNECTED, close
  (anything else)     → logged + ignored

Errors propagate via the futures so caller code awaiting send_data()
or linktest() sees them.
"""

from __future__ import annotations

import asyncio
import logging
import struct
from typing import Awaitable, Callable, Dict, Optional

from .messages import (
    HSMS_DATA,
    HSMS_DESELECT_REQ,
    HSMS_DESELECT_RSP,
    HSMS_LINKTEST_REQ,
    HSMS_LINKTEST_RSP,
    HSMS_REJECT_REQ,
    HSMS_SELECT_REQ,
    HSMS_SELECT_RSP,
    HSMS_SEPARATE_REQ,
    SecsMessage,
    decode_message,
    encode_message,
)
from .state import (
    SELECT_STATUS_COMMUNICATION_ESTABLISHED,
    HsmsConnectionError,
    HsmsRejectError,
    HsmsState,
    HsmsTimers,
    HsmsTimeoutError,
)

logger = logging.getLogger(__name__)


class HsmsConnection:
    """One HSMS link.

    Construct via `HsmsConnection.connect(host, port, ...)` (active /
    host side) or `HsmsConnection.accept(reader, writer, ...)` (passive
    / tool side, given an already-accepted socket).

    The connection owns a background reader task that demultiplexes
    inbound frames; the public methods (`send_data`, `linktest`,
    `recv_data_message`) are async and cooperate with that task via
    futures and queues.

    Typical active-side use:

        conn = await HsmsConnection.connect("10.0.1.42", 5000)
        reply = await conn.send_data(SecsMessage(stream=1, function=1, reply_expected=True))
        await conn.close()

    Typical passive-side use (inside an HsmsServer handler):

        async def handle(conn):
            while True:
                msg = await conn.recv_data_message()
                # ... compose reply ...
                await conn.send_data(reply_msg)
    """

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        timers: Optional[HsmsTimers] = None,
        session_id: int = 0,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._timers = timers or HsmsTimers()
        self._session_id = session_id
        self.state: HsmsState = HsmsState.NOT_SELECTED

        # Per-request reply matching. system_bytes (u4) → future awaiting reply.
        self._pending_replies: Dict[int, asyncio.Future[SecsMessage]] = {}
        # Pending control-message futures, keyed by s_type of the *response*.
        self._pending_select_rsp: Optional[asyncio.Future[SecsMessage]] = None
        self._pending_linktest_rsp: Dict[int, asyncio.Future[SecsMessage]] = {}
        # Set when the link transitions to SELECTED, used by passive-side
        # accept() to wake up without polling. Created lazily on first
        # use so the Event binds to the current event loop.
        self._selected_event: Optional[asyncio.Event] = None

        # Data-message queue for the application to poll via recv_data_message.
        # None = close sentinel; see recv_data_message.
        self._data_queue: asyncio.Queue[Optional[SecsMessage]] = asyncio.Queue()

        # Monotonically incrementing system_bytes for outbound requests.
        # 32-bit wrap is fine — we never have 2^32 in-flight messages.
        self._sys_bytes = 0

        # Write serialization. The asyncio StreamWriter is not safe for
        # concurrent writes; protect with a lock so multiple coroutines
        # can call send_data()/linktest() without interleaving frames.
        self._write_lock = asyncio.Lock()

        self._closed = False
        self._reader_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------
    # Construction — active connect, passive accept
    # ------------------------------------------------------------------

    @classmethod
    async def connect(
        cls,
        host: str,
        port: int,
        *,
        timers: Optional[HsmsTimers] = None,
        session_id: int = 0,
    ) -> "HsmsConnection":
        """Active connect: open TCP, do Select.req handshake within T7.

        Raises:
            HsmsTimeoutError on Select handshake T7 expiry.
            HsmsRejectError on Select.rsp with non-zero status.
            ConnectionError on TCP-level failure.
        """
        reader, writer = await asyncio.open_connection(host, port)
        conn = cls(reader, writer, timers=timers, session_id=session_id)
        conn._start_reader()
        try:
            await conn._select_active()
        except Exception:
            # If Select fails, tear down the half-open link.
            await conn.close()
            raise
        return conn

    @classmethod
    async def accept(
        cls,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        timers: Optional[HsmsTimers] = None,
        session_id: int = 0,
    ) -> "HsmsConnection":
        """Passive accept: given an already-accepted socket, wait for
        Select.req within T7.

        The reader task auto-responds with Select.rsp when the
        Select.req arrives, so this method only awaits the
        state-transition event.
        """
        conn = cls(reader, writer, timers=timers, session_id=session_id)
        conn._start_reader()
        try:
            await conn._wait_for_select_passive()
        except Exception:
            await conn.close()
            raise
        return conn

    # ------------------------------------------------------------------
    # Public messaging
    # ------------------------------------------------------------------

    async def send_data(
        self,
        msg: SecsMessage,
        *,
        system_bytes: Optional[int] = None,
    ) -> Optional[SecsMessage]:
        """Send a SECS data message. Returns the reply if `reply_expected`
        is set on `msg`, otherwise None.

        If a reply is expected, awaits it within T3. The peer's reply
        must arrive with the same `system_bytes` we assigned (or were
        passed) to be matched.

        Raises:
            HsmsConnectionError if the link is not SELECTED.
            HsmsTimeoutError if T3 expires before a matching reply.
        """
        if self.state != HsmsState.SELECTED:
            raise HsmsConnectionError(
                f"can only send data when SELECTED; current state is {self.state.value}"
            )

        sb = self._assign_system_bytes(msg, system_bytes)
        if msg.reply_expected:
            loop = asyncio.get_event_loop()
            future: asyncio.Future[SecsMessage] = loop.create_future()
            self._pending_replies[sb] = future
            try:
                await self._write_message(msg)
                return await asyncio.wait_for(future, timeout=self._timers.t3)
            except asyncio.TimeoutError as exc:
                self._pending_replies.pop(sb, None)
                raise HsmsTimeoutError(
                    f"T3 expired waiting for reply to {sxfy_msg(msg)} (system_bytes={sb})"
                ) from exc
        else:
            await self._write_message(msg)
            return None

    async def linktest(self) -> None:
        """Send Linktest.req; await Linktest.rsp within T6.

        Used as a keep-alive heartbeat. Does NOT auto-recover the link
        on T6 expiry — caller (or future auto-heartbeat task) handles
        the resulting connection-close.
        """
        if self.state == HsmsState.NOT_CONNECTED:
            raise HsmsConnectionError("cannot linktest on closed connection")

        sb = self._next_system_bytes()
        msg = SecsMessage(
            stream=0,
            function=0,
            s_type=HSMS_LINKTEST_REQ,
            system_bytes=sb,
            session_id=0xFFFF,  # Linktest carries the SDID 0xFFFF per spec
        )
        loop = asyncio.get_event_loop()
        future: asyncio.Future[SecsMessage] = loop.create_future()
        self._pending_linktest_rsp[sb] = future
        try:
            await self._write_message(msg)
            await asyncio.wait_for(future, timeout=self._timers.t6)
        except asyncio.TimeoutError as exc:
            self._pending_linktest_rsp.pop(sb, None)
            raise HsmsTimeoutError(
                f"T6 expired waiting for Linktest.rsp (system_bytes={sb})"
            ) from exc

    async def recv_data_message(self) -> SecsMessage:
        """Pull the next unsolicited data message from the inbound queue.

        Blocks until a data message arrives. Control messages
        (Linktest.req, Select.req, ...) are handled by the reader task
        and never appear here. Replies to outbound requests are
        routed to their pending futures, also not surfaced here.

        Raises HsmsConnectionError promptly when the link goes down —
        the reader task and close() push a None sentinel through the
        queue, so a coroutine already blocked here wakes deterministically
        instead of hanging until someone cancels it (the Phase 4.4
        equipment_handler flake). Messages queued before the close are
        still delivered first (the sentinel sits behind them).
        """
        if self.state == HsmsState.NOT_CONNECTED and self._data_queue.empty():
            raise HsmsConnectionError("cannot recv on closed connection")
        item = await self._data_queue.get()
        if item is None:
            # Re-arm so every subsequent (or concurrent) getter also wakes.
            self._data_queue.put_nowait(None)
            raise HsmsConnectionError("connection closed")
        return item

    async def close(self) -> None:
        """Close the connection. Sends Separate.req if possible, then
        tears down the TCP socket and the reader task.

        Idempotent — safe to call multiple times. After close, all
        pending futures complete with HsmsConnectionError so any
        coroutines awaiting replies wake up promptly.

        Implementation note: this method does NOT await `writer.wait_closed()`
        because doing so can hang when both sides race to close (server.stop()
        closes its connections while the client-side reader is mid-read).
        The writer.close() schedules the FIN; the kernel finishes the
        teardown asynchronously, and we don't need to wait."""
        if self._closed:
            return
        self._closed = True
        self.state = HsmsState.NOT_CONNECTED

        # Best-effort: try to send Separate.req before closing TCP.
        # Use a tight timeout so a stuck peer doesn't delay shutdown.
        try:
            sep_msg = SecsMessage(
                stream=0,
                function=0,
                s_type=HSMS_SEPARATE_REQ,
                system_bytes=self._next_system_bytes(),
            )
            await asyncio.wait_for(self._write_message(sep_msg), timeout=0.2)
        except Exception:  # noqa: BLE001
            pass

        try:
            self._writer.close()
        except Exception:  # noqa: BLE001
            pass

        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()

        # Drain pending futures so any await-ing coroutines wake up.
        for fut in self._pending_replies.values():
            if not fut.done():
                fut.set_exception(HsmsConnectionError("connection closed"))
        self._pending_replies.clear()
        for fut in self._pending_linktest_rsp.values():
            if not fut.done():
                fut.set_exception(HsmsConnectionError("connection closed"))
        self._pending_linktest_rsp.clear()
        if self._pending_select_rsp is not None and not self._pending_select_rsp.done():
            self._pending_select_rsp.set_exception(HsmsConnectionError("connection closed"))
            self._pending_select_rsp = None

        # Wake any coroutine blocked in recv_data_message.
        self._data_queue.put_nowait(None)

    # ------------------------------------------------------------------
    # Internals — handshake
    # ------------------------------------------------------------------

    async def _select_active(self) -> None:
        """Send Select.req, await Select.rsp within T7."""
        loop = asyncio.get_event_loop()
        self._pending_select_rsp = loop.create_future()
        sb = self._next_system_bytes()
        await self._write_message(
            SecsMessage(
                stream=0,
                function=0,
                s_type=HSMS_SELECT_REQ,
                system_bytes=sb,
                session_id=self._session_id,
            )
        )
        try:
            rsp = await asyncio.wait_for(self._pending_select_rsp, timeout=self._timers.t7)
        except asyncio.TimeoutError as exc:
            raise HsmsTimeoutError("T7 expired during Select handshake") from exc
        finally:
            self._pending_select_rsp = None
        # Select.rsp status is in the system_bytes? No — actually it's
        # encoded in header byte 3's low 7 bits per E37, repurposing
        # the function field for the SelectStatus. We surface it that way.
        select_status = rsp.function
        if select_status != SELECT_STATUS_COMMUNICATION_ESTABLISHED:
            raise HsmsRejectError(f"Select.rsp returned status {select_status}")
        # state already set by reader task when the rsp arrived

    async def _wait_for_select_passive(self) -> None:
        """Wait for Select.req from peer within T7. Reader task
        auto-sends Select.rsp and signals via `_selected_event`."""
        self._selected_event = asyncio.Event()
        if self.state == HsmsState.SELECTED:
            return  # already transitioned by the reader task
        try:
            await asyncio.wait_for(self._selected_event.wait(), timeout=self._timers.t7)
        except asyncio.TimeoutError as exc:
            raise HsmsTimeoutError("T7 expired waiting for Select.req") from exc
        if self._closed:
            raise HsmsConnectionError("connection closed before Select.req")

    # ------------------------------------------------------------------
    # Internals — reader task
    # ------------------------------------------------------------------

    def _start_reader(self) -> None:
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        """Read frames forever, route them. Exits on EOF, error, or close()."""
        try:
            while not self._closed:
                frame = await self._read_one_frame()
                if frame is None:
                    break
                try:
                    msg = decode_message(frame)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("HSMS: dropping malformed frame: %s", exc)
                    continue
                await self._route_inbound(msg)
        except asyncio.CancelledError:
            return
        except (ConnectionResetError, asyncio.IncompleteReadError):
            pass
        except Exception:  # noqa: BLE001
            logger.exception("HSMS reader task crashed")
        finally:
            self.state = HsmsState.NOT_CONNECTED
            # Wake anyone blocked in recv_data_message — EOF/error exits
            # previously left them hanging forever.
            self._data_queue.put_nowait(None)

    async def _read_one_frame(self) -> Optional[bytes]:
        """Read one length-prefixed frame from the socket. Returns the
        frame bytes (including the 4-byte prefix) or None on clean EOF."""
        try:
            length_bytes = await self._reader.readexactly(4)
        except asyncio.IncompleteReadError:
            return None
        length = struct.unpack(">I", length_bytes)[0]
        if length < 10 or length > 0x00FFFFFF:
            # Sanity-check; the spec doesn't define a max, but anything
            # over 16 MB is almost certainly corruption.
            logger.warning("HSMS: implausible frame length %d, dropping connection", length)
            return None
        body = await self._reader.readexactly(length)
        return length_bytes + body

    async def _route_inbound(self, msg: SecsMessage) -> None:
        """Dispatch one inbound message based on s_type."""
        s = msg.s_type

        if s == HSMS_DATA:
            # Match against pending reply futures first; otherwise enqueue
            # for the application to pull via recv_data_message.
            fut = self._pending_replies.pop(msg.system_bytes, None)
            if fut is not None and not fut.done():
                fut.set_result(msg)
            else:
                await self._data_queue.put(msg)
            return

        if s == HSMS_LINKTEST_REQ:
            # Auto-respond. Linktest carries SDID 0xFFFF per E37.
            await self._write_message(
                SecsMessage(
                    stream=0,
                    function=0,
                    s_type=HSMS_LINKTEST_RSP,
                    session_id=0xFFFF,
                    system_bytes=msg.system_bytes,
                )
            )
            return

        if s == HSMS_LINKTEST_RSP:
            fut = self._pending_linktest_rsp.pop(msg.system_bytes, None)
            if fut is not None and not fut.done():
                fut.set_result(msg)
            return

        if s == HSMS_SELECT_REQ:
            # Auto-respond, transition, signal anyone awaiting the
            # passive-side handshake.
            await self._write_message(
                SecsMessage(
                    stream=0,
                    function=SELECT_STATUS_COMMUNICATION_ESTABLISHED,
                    s_type=HSMS_SELECT_RSP,
                    session_id=msg.session_id,
                    system_bytes=msg.system_bytes,
                )
            )
            self.state = HsmsState.SELECTED
            if self._selected_event is not None:
                self._selected_event.set()
            return

        if s == HSMS_SELECT_RSP:
            self.state = HsmsState.SELECTED
            if self._pending_select_rsp is not None and not self._pending_select_rsp.done():
                self._pending_select_rsp.set_result(msg)
            return

        if s == HSMS_SEPARATE_REQ:
            logger.info("HSMS: peer sent Separate.req; closing")
            asyncio.create_task(self.close())
            return

        if s in (HSMS_DESELECT_REQ, HSMS_DESELECT_RSP, HSMS_REJECT_REQ):
            # Not modeled in v1 — log and continue. Real Deselect would
            # transition back to NOT_SELECTED; in practice HSMS users
            # close the TCP socket instead.
            logger.info("HSMS: ignoring unsupported s_type=%d", s)
            return

        logger.warning("HSMS: unknown s_type=%d", s)

    # ------------------------------------------------------------------
    # Internals — write
    # ------------------------------------------------------------------

    async def _write_message(self, msg: SecsMessage) -> None:
        async with self._write_lock:
            self._writer.write(encode_message(msg))
            await self._writer.drain()

    # ------------------------------------------------------------------
    # Internals — system_bytes assignment
    # ------------------------------------------------------------------

    def _next_system_bytes(self) -> int:
        self._sys_bytes = (self._sys_bytes + 1) & 0xFFFFFFFF
        if self._sys_bytes == 0:
            # Avoid the all-zero value — some equipment treats it as
            # "no transaction id" and we'd get reply-matching ambiguity.
            self._sys_bytes = 1
        return self._sys_bytes

    def _assign_system_bytes(self, msg: SecsMessage, override: Optional[int]) -> int:
        sb = override if override is not None else self._next_system_bytes()
        # Mutate in place — the dataclass isn't frozen, and we don't
        # want callers to have to manage system_bytes themselves.
        msg.system_bytes = sb
        return sb


# ---------------------------------------------------------------------------
# Server — passive listener that produces HsmsConnections
# ---------------------------------------------------------------------------


class HsmsServer:
    """TCP server that accepts HSMS connections.

    Construct with a handler coroutine; `start(host, port)` binds and
    listens. Each accepted socket goes through `HsmsConnection.accept`
    (Select.req handshake) before the handler is invoked.

    The handler runs in its own asyncio task; lifetime is bound to the
    connection. When the handler returns, the connection is closed.
    """

    def __init__(
        self,
        handler: Callable[["HsmsConnection"], Awaitable[None]],
        *,
        timers: Optional[HsmsTimers] = None,
    ) -> None:
        self._handler = handler
        self._timers = timers or HsmsTimers()
        self._server: Optional[asyncio.AbstractServer] = None
        self._connections: set[HsmsConnection] = set()

    async def start(self, host: str = "0.0.0.0", port: int = 0) -> int:
        """Bind + start listening. Returns the bound port (useful when
        port=0 lets the OS pick)."""
        self._server = await asyncio.start_server(self._on_accept, host, port)
        sockets = self._server.sockets or ()
        if not sockets:
            raise RuntimeError("HsmsServer: no listening sockets after start")
        return sockets[0].getsockname()[1]

    async def stop(self) -> None:
        """Stop accepting + close all live connections in parallel.

        Serial close() blocks each connection's drain on the previous
        one's; parallel close completes in O(1) wall time regardless
        of how many connections are open."""
        if self._server is None:
            return
        self._server.close()
        # Close live connections BEFORE awaiting wait_closed(): since
        # Python 3.12 (gh-79033) wait_closed also waits for the per-
        # connection handler coroutines to finish — and those only end
        # when their connection closes. The old order (wait first,
        # close after) deadlocked server shutdown on 3.12+ whenever any
        # client was still connected. Caught by
        # test_server_stop_closes_all_connections the day the dormant
        # pc suite was woken (Phase 4.1).
        if self._connections:
            await asyncio.gather(
                *(conn.close() for conn in list(self._connections)),
                return_exceptions=True,
            )
        self._connections.clear()
        await self._server.wait_closed()
        self._server = None

    async def _on_accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            conn = await HsmsConnection.accept(reader, writer, timers=self._timers)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HsmsServer: select handshake failed: %s", exc)
            return
        self._connections.add(conn)
        try:
            await self._handler(conn)
        except Exception:  # noqa: BLE001
            logger.exception("HsmsServer: handler raised")
        finally:
            self._connections.discard(conn)
            await conn.close()


# ---------------------------------------------------------------------------
# Small label helper (kept here to avoid a circular import with messages.py)
# ---------------------------------------------------------------------------


def sxfy_msg(msg: SecsMessage) -> str:
    return f"S{msg.stream}F{msg.function}"

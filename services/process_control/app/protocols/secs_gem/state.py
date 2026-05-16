"""HSMS state machine + timer constants.

SEMI E37 defines a three-state model for an HSMS link:

  NOT_CONNECTED — no TCP socket
  NOT_SELECTED  — TCP open, but no SECS session yet (Select.req not sent/received)
  SELECTED      — Select handshake complete; data messages allowed

Transitions (active side, host-initiated):
  NOT_CONNECTED -- TCP connect -->        NOT_SELECTED
  NOT_SELECTED  -- send Select.req, recv Select.rsp(status=0) within T7 -->  SELECTED
  SELECTED      -- send Separate.req | TCP close -->  NOT_CONNECTED
  NOT_SELECTED  -- T7 expires --> NOT_CONNECTED (close TCP)

Transitions (passive side, tool-initiated):
  NOT_CONNECTED -- TCP accept -->         NOT_SELECTED
  NOT_SELECTED  -- recv Select.req, send Select.rsp(status=0) within T7 --> SELECTED
  SELECTED      -- recv Separate.req | peer TCP close --> NOT_CONNECTED
  NOT_SELECTED  -- T7 expires --> NOT_CONNECTED

Timers (SEMI E37 §10)
---------------------
T3: Reply Timeout              default 45 s
    Per-message; how long to wait for a data-message reply (Wbit=1).

T5: Connect Separation Timeout default 10 s
    Active side only; min time between TCP-connect attempts after a
    failure. Not yet exercised in this PR (no auto-reconnect).

T6: Control Message Timeout    default  5 s
    How long to wait for a Select.rsp, Linktest.rsp, etc.

T7: NOT_SELECTED Timeout       default 10 s
    How long to wait for the Select handshake to complete after TCP
    establishment. If exceeded, the side that's timing out closes.

T8: Network Intercharacter     default  5 s
    Modern asyncio reads the whole length-prefixed frame as one
    `readexactly()`; this manifests as a wait_for() around the read.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class HsmsState(str, Enum):
    """One of the three states defined by SEMI E37 §9. Stored as a
    string so it serializes cleanly into log records / metrics."""

    NOT_CONNECTED = "not_connected"
    NOT_SELECTED = "not_selected"
    SELECTED = "selected"


@dataclass(frozen=True)
class HsmsTimers:
    """SEMI E37 timer values. Defaults are the spec-recommended ones;
    fab integrators tune these per-tool when characteristics warrant
    (slow legacy tools sometimes need T3 > 45 s for parametric
    sweeps; high-loss networks tighten T6).

    All values are seconds. `t5` is included for future auto-reconnect
    but isn't exercised by this PR's transport.
    """

    t3: float = 45.0  # reply timeout (data message with Wbit)
    t5: float = 10.0  # connect separation (active retry pacing)
    t6: float = 5.0  # control message timeout (Select.rsp, Linktest.rsp)
    t7: float = 10.0  # NOT_SELECTED timeout (Select handshake)
    t8: float = 5.0  # intercharacter timeout (single-frame read)


class HsmsConnectionError(Exception):
    """Base class for HSMS transport / state-machine errors."""


class HsmsTimeoutError(HsmsConnectionError):
    """A T3/T6/T7/T8 timer expired before the expected message arrived."""


class HsmsRejectError(HsmsConnectionError):
    """Peer sent Reject.req or Select.rsp with non-zero status."""


# Select.rsp status codes (SEMI E37 §10.5.3).
SELECT_STATUS_COMMUNICATION_ESTABLISHED = 0
SELECT_STATUS_ALREADY_ACTIVE = 1
SELECT_STATUS_NOT_READY = 2
SELECT_STATUS_CONNECT_EXHAUST = 3

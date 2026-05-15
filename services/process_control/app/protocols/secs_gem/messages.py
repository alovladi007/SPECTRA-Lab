"""SECS-II message structure — what a fab tool actually sends and receives.

A SECS-II message identifies itself by (stream, function) — two
small integers that name the message type in the standard. Streams
group related messages (S1 = equipment status, S2 = setup, S5 =
exceptions, S6 = data collection, S7 = process program management,
...). Within a stream, the function number identifies the specific
message (S1F1 = "Are You There Request", S6F11 = "Event Report Send").

Wire format (HSMS / SECS-II)
----------------------------
Each transmitted SECS message is framed with a 4-byte big-endian
length prefix (covers the 10-byte header + body bytes) followed by:

  Header (10 bytes total):
    Session ID         (U2)   — assigned at link-establishment time
    Header Byte 2      (U1)   — bit 7 = Wbit (reply expected), bits 6-0 = stream
    Header Byte 3      (U1)   — bit 7 = E (end-of-block, always 1 in HSMS),
                                bits 6-0 = function
    PType              (U1)   — protocol type (0 for SECS-II)
    SType              (U1)   — session type:
                                  0 = data message
                                  1 = Select.req,    2 = Select.rsp
                                  3 = Deselect.req,  4 = Deselect.rsp
                                  5 = Linktest.req,  6 = Linktest.rsp
                                  9 = Separate.req
                                  ...
    System Bytes       (U4)   — transaction id, mirrored in the reply

  Body: the encoded SECS-II item tree (one root item, typically a List).

Reply convention
----------------
Replies use the same `stream` as the request and an even `function`
number that's `request_function + 1`. So S6F11 (Event Report Send,
odd) gets S6F12 (Event Report Acknowledge, even). Even-function
messages don't carry a Wbit (no reply-expected) by convention.

What this module provides
-------------------------
- `SecsMessage` dataclass — stream, function, reply_expected (Wbit),
  session_id, system_bytes, body (optional `SecsItem`).
- `encode_message(msg)` → HSMS-framed bytes (length-prefixed,
  ready-to-send).
- `decode_message(bytes)` → `SecsMessage`. Validates the length
  prefix, parses the 10-byte header, decodes the body item tree.
- HSMS session-type constants (`HSMS_DATA`, `HSMS_SELECT_REQ`, etc.)
  so callers can build control messages.

What's NOT in this module
-------------------------
- Transport / TCP socket plumbing — future PR.
- HSMS state machine (NOT_CONNECTED → CONNECTED → NOT_SELECTED →
  SELECTED → ...) — future PR, on top of this codec.
- GEM-level semantics (collection events, status variable IDs,
  alarm IDs) — future PRs once tools start exchanging messages.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Optional

from .items import SecsDecodeError, SecsItem, decode_item

# HSMS session types (SType byte). 0 = data message; 1-9 = link control.
HSMS_DATA = 0
HSMS_SELECT_REQ = 1
HSMS_SELECT_RSP = 2
HSMS_DESELECT_REQ = 3
HSMS_DESELECT_RSP = 4
HSMS_LINKTEST_REQ = 5
HSMS_LINKTEST_RSP = 6
HSMS_REJECT_REQ = 7
HSMS_SEPARATE_REQ = 9

# PType: 0 = SECS-II message format. Other values are reserved/proprietary.
PTYPE_SECS_II = 0


@dataclass
class SecsMessage:
    """One SECS-II message — header fields + optional body item.

    `body` is None for header-only messages (link control, Are-You-There,
    acks). When a body is present it's a single SECS item (typically a
    List of children).

    `reply_expected` corresponds to the Wbit in the spec — if True,
    the sender expects a reply with matching `system_bytes`. Even-
    function (reply) messages always have Wbit=0.

    `session_id` and `system_bytes` are link-state plumbing the
    transport layer manages; for tests / direct encoding callers
    typically pass them explicitly.
    """

    stream: int  # 0-127
    function: int  # 0-127
    reply_expected: bool = False
    body: Optional[SecsItem] = None
    session_id: int = 0
    system_bytes: int = 0
    s_type: int = HSMS_DATA  # 0 for data; non-zero for HSMS control msgs
    p_type: int = PTYPE_SECS_II

    def __post_init__(self) -> None:
        if not 0 <= self.stream <= 127:
            raise ValueError(f"stream must be in [0, 127], got {self.stream}")
        if not 0 <= self.function <= 127:
            raise ValueError(f"function must be in [0, 127], got {self.function}")
        if self.s_type != HSMS_DATA and self.body is not None:
            # HSMS control messages don't carry a SECS-II body. Tests can
            # set both intentionally for round-trip; we don't reject
            # outright because the spec is silent on it, but flag it.
            pass  # leave it; round-trip remains lossless.


# ---------------------------------------------------------------------------
# Header encode / decode
# ---------------------------------------------------------------------------


def _encode_header(msg: SecsMessage) -> bytes:
    """Build the 10-byte HSMS header for `msg`."""
    # Header byte 2: bit 7 = Wbit, bits 6-0 = stream.
    hbyte2 = ((1 if msg.reply_expected else 0) << 7) | (msg.stream & 0x7F)
    # Header byte 3: bit 7 = E (end-of-block, always 1 in HSMS — there's no
    # multi-block flow on HSMS the way SECS-I has), bits 6-0 = function.
    hbyte3 = (1 << 7) | (msg.function & 0x7F)
    return (
        struct.pack(">H", msg.session_id & 0xFFFF)
        + bytes([hbyte2 & 0xFF, hbyte3 & 0xFF])
        + bytes([msg.p_type & 0xFF, msg.s_type & 0xFF])
        + struct.pack(">I", msg.system_bytes & 0xFFFFFFFF)
    )


def _decode_header(buf: bytes, offset: int = 0) -> SecsMessage:
    """Parse the 10-byte HSMS header at `offset`. Returns a
    `SecsMessage` with no body — caller fills body from the bytes after."""
    if offset + 10 > len(buf):
        raise SecsDecodeError(
            f"buffer too short for HSMS header (need 10 bytes at {offset}, "
            f"have {len(buf) - offset})"
        )
    session_id = struct.unpack(">H", buf[offset : offset + 2])[0]
    hbyte2 = buf[offset + 2]
    hbyte3 = buf[offset + 3]
    p_type = buf[offset + 4]
    s_type = buf[offset + 5]
    system_bytes = struct.unpack(">I", buf[offset + 6 : offset + 10])[0]

    reply_expected = bool(hbyte2 & 0x80)
    stream = hbyte2 & 0x7F
    # bit 7 of hbyte3 is the E bit (end-of-block). We don't surface it as
    # a flag because HSMS always has E=1; if a non-HSMS SECS-I stream
    # were parsed, we'd want to expose it.
    function = hbyte3 & 0x7F

    return SecsMessage(
        stream=stream,
        function=function,
        reply_expected=reply_expected,
        body=None,
        session_id=session_id,
        system_bytes=system_bytes,
        s_type=s_type,
        p_type=p_type,
    )


# ---------------------------------------------------------------------------
# Message-level encode / decode (HSMS-framed)
# ---------------------------------------------------------------------------


def encode_message(msg: SecsMessage) -> bytes:
    """Encode `msg` as a fully-framed HSMS message:
    [4-byte length] [10-byte header] [body bytes].

    Length covers the header + body, NOT itself. Receiver reads 4 bytes,
    interprets as U4 big-endian length, then reads that many more bytes
    to get the rest of the frame.
    """
    header = _encode_header(msg)
    body_bytes = msg.body.encode() if msg.body is not None else b""
    payload = header + body_bytes
    length_prefix = struct.pack(">I", len(payload))
    return length_prefix + payload


def decode_message(buf: bytes) -> SecsMessage:
    """Decode a fully-framed HSMS message from `buf`.

    Validates: length prefix matches buffer size, header parses, body
    (if present) decodes as a single SECS-II item. Raises
    `SecsDecodeError` on any mismatch — partial / streaming reads
    should buffer until the length prefix's worth of bytes is available
    before calling this.
    """
    if len(buf) < 4:
        raise SecsDecodeError(f"buffer too short for length prefix: {len(buf)}/4")
    declared_length = struct.unpack(">I", buf[:4])[0]
    if declared_length + 4 != len(buf):
        raise SecsDecodeError(
            f"declared length {declared_length} + 4-byte prefix does not match "
            f"buffer size {len(buf)}"
        )
    if declared_length < 10:
        raise SecsDecodeError(f"declared length {declared_length} less than 10-byte HSMS header")

    msg = _decode_header(buf, offset=4)
    body_start = 4 + 10  # length prefix + header
    body_length = declared_length - 10  # body is whatever's left after header

    if body_length > 0:
        item, consumed = decode_item(buf, body_start)
        if consumed != body_length:
            raise SecsDecodeError(
                f"body length mismatch: declared {body_length}, decoded {consumed}"
            )
        msg.body = item
    return msg


# ---------------------------------------------------------------------------
# Helpers for stream/function naming
# ---------------------------------------------------------------------------


def sxfy(msg: SecsMessage) -> str:
    """Render the (stream, function) pair as the conventional "SnFm"
    label fab engineers use in logs and docs (e.g. "S6F11")."""
    return f"S{msg.stream}F{msg.function}"


def is_reply(msg: SecsMessage) -> bool:
    """Reply messages have even function numbers per SEMI E5 convention."""
    return msg.function % 2 == 0 and msg.function != 0


def is_primary(msg: SecsMessage) -> bool:
    """Primary (request) messages have odd function numbers."""
    return msg.function % 2 == 1

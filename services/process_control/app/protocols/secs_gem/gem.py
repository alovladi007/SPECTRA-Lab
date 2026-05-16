"""GEM application-layer helpers — typed parsers/builders for the
specific SECS-II messages every fab integration actually uses.

The codec (items.py + messages.py) handles bytes ↔ generic
SecsItem/SecsMessage; the transport (transport.py) handles HSMS
plumbing. This module sits above both and gives application code a
clean, typed Python surface for the SEMI E5 messages that carry
the real fab signals:

Collection events
-----------------
S6F11 (Event Report Send)        — tool reports a CEID with attached reports
S6F12 (Event Report Acknowledge) — host acks

S6F11 is the workhorse data-collection message — every "die-tested",
"chuck-loaded", "process-started" event from a fab tool comes through
this path. The body shape (SEMI E5 §6.20):

    L,3
      <DATAID    U4>
      <CEID      U4>
      <RPT       L,n>           — n reports linked to this CEID
        L,2
          <RPTID U4>
          <V     L,m>           — m values, types vary per report def

Status (host-initiated polling)
-------------------------------
S1F3 (Selected Equipment Status Request) — host asks for these SVIDs
S1F4 (Selected Equipment Status Data)    — tool replies with values

Used for "give me the current chamber temperature / gas flow / wafer
position" polling. The S1F3 body is a list of SVIDs, S1F4 is the
parallel list of values.

Alarms
------
S5F1 (Alarm Report Send)         — tool reports alarm fired or cleared
S5F2 (Alarm Report Acknowledge)  — host acks

S5F1's ALCD byte bit 7 is the set/clear flag; ALID identifies the
alarm; ALTX is human-readable text.

What this module does NOT include (yet)
---------------------------------------
- S2F33 (Define Report) / S2F35 (Link Event Report) / S2F37 (Enable
  CER): the host-side setup of which CEIDs to subscribe to and what
  reports they carry. Falls into "configuration" — the future GEM
  state-model layer.
- S7F* process program management — needed for recipe transfer but
  not yet driven by the platform.
- S10F* terminal services (operator screens) — niche.
- S5F3 (Alarm Enable/Disable) — alarms are always-on for v1.

These all extend naturally on top of the codec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .items import (
    SecsItem,
    SecsItemBinary,
    SecsItemList,
    SecsItemU4,
    ascii_,
    binary,
    list_,
    u4,
)
from .messages import SecsMessage


# ---------------------------------------------------------------------------
# Collection events — S6F11 / S6F12
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CollectionEventReport:
    """One report block inside an S6F11 event.

    Each report is identified by `rptid` and carries `values` — a list
    of decoded SecsItems whose meaning is defined by the host's prior
    S2F33 (Define Report) registration. Most fab tools use small,
    fixed-shape reports: e.g. RPTID 1001 = "wafer id (ASCII) +
    chuck position (U4) + measured Vth (F4)".
    """

    rptid: int
    values: List[SecsItem] = field(default_factory=list)


@dataclass(frozen=True)
class CollectionEvent:
    """One CEID firing.

    `dataid` is the tool's monotonic correlation id (per E5 it's the
    transaction id the tool assigns; many implementations reuse the
    system_bytes from the HSMS header but it's a separate field in
    the message body). Reliability/yield analytics typically index
    by (lot, wafer, ceid) and ignore dataid; we surface it for
    correlation tracing.

    `ceid` is the collection event id — the fab's "what just happened"
    code. Common values: CEID 1 = "Process Started", CEID 2 = "Process
    Completed", but the exact mapping is per-tool.
    """

    dataid: int
    ceid: int
    reports: List[CollectionEventReport] = field(default_factory=list)


class GemMessageError(Exception):
    """Raised when a SECS-II message can't be parsed as the expected
    GEM-level shape (S6F11 with wrong nesting, etc.)."""


def _expect_list(item: SecsItem, where: str) -> SecsItemList:
    if not isinstance(item, SecsItemList):
        raise GemMessageError(f"expected SecsItemList at {where}, got {type(item).__name__}")
    return item


def _expect_u4_scalar(item: SecsItem, where: str) -> int:
    if not isinstance(item, SecsItemU4):
        raise GemMessageError(f"expected SecsItemU4 at {where}, got {type(item).__name__}")
    if not item.value:
        raise GemMessageError(f"empty U4 at {where}")
    return item.value[0]


def parse_s6f11(msg: SecsMessage) -> CollectionEvent:
    """Parse the body of an S6F11 (Event Report Send) into a CollectionEvent.

    Strict on shape — any deviation from the spec raises GemMessageError
    rather than silently producing partial data. Common breakage modes
    we've seen on real tools:
      - Reports list nested one level too deep (vendor bug; surface it)
      - DATAID as I4 instead of U4 (we accept U4 only; cast at codec layer
        if needed)
      - Missing reports list entirely (some tools omit when no reports)
    """
    if msg.stream != 6 or msg.function != 11:
        raise GemMessageError(f"expected S6F11, got S{msg.stream}F{msg.function}")
    if msg.body is None:
        raise GemMessageError("S6F11 has no body")

    top = _expect_list(msg.body, "S6F11 body")
    if len(top.items) != 3:
        raise GemMessageError(
            f"S6F11 body should be L,3 (DATAID, CEID, RPT); got L,{len(top.items)}"
        )

    dataid = _expect_u4_scalar(top.items[0], "S6F11 DATAID")
    ceid = _expect_u4_scalar(top.items[1], "S6F11 CEID")
    rpt_list = _expect_list(top.items[2], "S6F11 RPT list")

    reports: List[CollectionEventReport] = []
    for idx, rpt_block in enumerate(rpt_list.items):
        block = _expect_list(rpt_block, f"S6F11 RPT[{idx}]")
        if len(block.items) != 2:
            raise GemMessageError(
                f"S6F11 RPT[{idx}] should be L,2 (RPTID, V); got L,{len(block.items)}"
            )
        rptid = _expect_u4_scalar(block.items[0], f"S6F11 RPT[{idx}] RPTID")
        v_list = _expect_list(block.items[1], f"S6F11 RPT[{idx}] V list")
        reports.append(CollectionEventReport(rptid=rptid, values=list(v_list.items)))

    return CollectionEvent(dataid=dataid, ceid=ceid, reports=reports)


def build_s6f11(
    event: CollectionEvent,
    *,
    reply_expected: bool = True,
    session_id: int = 0,
    system_bytes: int = 0,
) -> SecsMessage:
    """Build an S6F11 message for the given event.

    Default `reply_expected=True` matches what every real fab tool
    sends — the host is expected to ack with S6F12.
    """
    body = list_(
        [
            u4(event.dataid),
            u4(event.ceid),
            list_(
                [
                    list_(
                        [
                            u4(rpt.rptid),
                            list_(list(rpt.values)),
                        ]
                    )
                    for rpt in event.reports
                ]
            ),
        ]
    )
    return SecsMessage(
        stream=6,
        function=11,
        reply_expected=reply_expected,
        body=body,
        session_id=session_id,
        system_bytes=system_bytes,
    )


def build_s6f12(
    ackc6: int = 0,
    *,
    session_id: int = 0,
    system_bytes: int = 0,
) -> SecsMessage:
    """Build the S6F12 acknowledge.

    ACKC6 = 0 means accepted; any non-zero value is a refusal code
    (see SEMI E5 table 13.5). The host calls this when it has
    received and processed the S6F11.
    """
    return SecsMessage(
        stream=6,
        function=12,
        reply_expected=False,
        body=binary(bytes([ackc6 & 0xFF])),
        session_id=session_id,
        system_bytes=system_bytes,
    )


# ---------------------------------------------------------------------------
# Status polling — S1F3 / S1F4
# ---------------------------------------------------------------------------


def build_s1f3(
    svids: List[int],
    *,
    session_id: int = 0,
    system_bytes: int = 0,
) -> SecsMessage:
    """Build S1F3 (Selected Equipment Status Request).

    Empty `svids` is legal — it asks for ALL status variables (the
    tool returns its full SVID list). For routine polling, pass the
    handful of SVIDs the dashboard actually displays.
    """
    body = list_([u4(sv) for sv in svids])
    return SecsMessage(
        stream=1,
        function=3,
        reply_expected=True,
        body=body,
        session_id=session_id,
        system_bytes=system_bytes,
    )


def parse_s1f4(msg: SecsMessage) -> List[SecsItem]:
    """Parse the body of S1F4 (Selected Equipment Status Data).

    The body is `L,n` of SECS items — each value is whatever type
    the tool's SVID definition uses (typically U4, F4, F8, or ASCII).
    We return the list of raw SecsItems so the caller can match
    them positionally against the S1F3 request's SVID list.

    Raises GemMessageError if the body isn't a list (some tools
    return BINARY on protocol errors — that's not a valid S1F4).
    """
    if msg.stream != 1 or msg.function != 4:
        raise GemMessageError(f"expected S1F4, got S{msg.stream}F{msg.function}")
    if msg.body is None:
        raise GemMessageError("S1F4 has no body")
    top = _expect_list(msg.body, "S1F4 body")
    return list(top.items)


# ---------------------------------------------------------------------------
# Alarms — S5F1 / S5F2
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Alarm:
    """One alarm report from S5F1.

    `alcd` is the alarm code byte. Bit 7 (0x80) is the set/clear flag:
      0x80 set   → alarm has fired (still active)
      0x00 clear → alarm has cleared (returned to normal)
    Bits 6-0 carry severity per SEMI E30:
      1 = info, 2 = warning, 3 = minor, 4 = major, 5 = critical, etc.

    `alid` uniquely identifies the alarm condition (e.g. ALID 1001 =
    "Chamber pressure out of range").

    `altx` is human-readable description shipped with each alarm,
    typically truncated to ~80 chars per spec.
    """

    alcd: int
    alid: int
    altx: str

    @property
    def is_set(self) -> bool:
        """True if this is an alarm-set notification (bit 7 of alcd)."""
        return bool(self.alcd & 0x80)

    @property
    def severity(self) -> int:
        """Severity code, bits 6-0 of alcd."""
        return self.alcd & 0x7F


def parse_s5f1(msg: SecsMessage) -> Alarm:
    """Parse the body of S5F1 (Alarm Report Send).

    Body shape per SEMI E5 §5.4:
        L,3
          <ALCD B,1>
          <ALID U4>
          <ALTX A>
    """
    if msg.stream != 5 or msg.function != 1:
        raise GemMessageError(f"expected S5F1, got S{msg.stream}F{msg.function}")
    if msg.body is None:
        raise GemMessageError("S5F1 has no body")
    top = _expect_list(msg.body, "S5F1 body")
    if len(top.items) != 3:
        raise GemMessageError(f"S5F1 body should be L,3 (ALCD, ALID, ALTX); got L,{len(top.items)}")

    alcd_item = top.items[0]
    if not isinstance(alcd_item, SecsItemBinary):
        raise GemMessageError(f"S5F1 ALCD should be Binary, got {type(alcd_item).__name__}")
    if len(alcd_item.value) != 1:
        raise GemMessageError(f"S5F1 ALCD should be 1 byte, got {len(alcd_item.value)}")
    alcd = alcd_item.value[0]
    alid = _expect_u4_scalar(top.items[1], "S5F1 ALID")
    altx_item = top.items[2]
    from .items import SecsItemAscii

    if not isinstance(altx_item, SecsItemAscii):
        raise GemMessageError(f"S5F1 ALTX should be ASCII, got {type(altx_item).__name__}")
    return Alarm(alcd=alcd, alid=alid, altx=altx_item.value)


def build_s5f1(
    alarm: Alarm,
    *,
    reply_expected: bool = True,
    session_id: int = 0,
    system_bytes: int = 0,
) -> SecsMessage:
    """Build S5F1 for an alarm. Tool-side usually calls this; the host
    side uses it in tests and simulators."""
    body = list_(
        [
            binary(bytes([alarm.alcd & 0xFF])),
            u4(alarm.alid),
            ascii_(alarm.altx),
        ]
    )
    return SecsMessage(
        stream=5,
        function=1,
        reply_expected=reply_expected,
        body=body,
        session_id=session_id,
        system_bytes=system_bytes,
    )


def build_s5f2(
    ackc5: int = 0,
    *,
    session_id: int = 0,
    system_bytes: int = 0,
) -> SecsMessage:
    """Build S5F2 (Alarm Report Acknowledge).

    ACKC5 = 0 means accepted; non-zero is a refusal. Hosts typically
    just always accept (the alarm has already fired; refusing the
    notification doesn't unfire it).
    """
    return SecsMessage(
        stream=5,
        function=2,
        reply_expected=False,
        body=binary(bytes([ackc5 & 0xFF])),
        session_id=session_id,
        system_bytes=system_bytes,
    )

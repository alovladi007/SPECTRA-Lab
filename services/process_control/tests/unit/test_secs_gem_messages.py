"""Tests for the GEM application-layer helpers.

Strategy: build a SecsMessage with one of the builders, send it through
the codec round-trip (encode → decode_message), then run the parser.
That exercises the full bytes-through stack — not just the helper's
own logic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.protocols.secs_gem import (  # noqa: E402
    Alarm,
    CollectionEvent,
    CollectionEventReport,
    GemMessageError,
    SecsItemAscii,
    SecsItemBinary,
    SecsItemF8,
    SecsItemList,
    SecsItemU2,
    SecsItemU4,
    SecsMessage,
    ascii_,
    binary,
    build_s1f3,
    build_s5f1,
    build_s5f2,
    build_s6f11,
    build_s6f12,
    decode_message,
    encode_message,
    f8,
    list_,
    parse_s1f4,
    parse_s5f1,
    parse_s6f11,
    u4,
)


# ---------------------------------------------------------------------------
# Helper: encode → decode_message round-trip
# ---------------------------------------------------------------------------


def _round_trip(msg: SecsMessage) -> SecsMessage:
    """Encode + decode the message through the wire codec. Catches bugs
    where the builder produces a body that wouldn't actually round-trip
    on real wire (e.g. type mismatch the wire codec rejects)."""
    return decode_message(encode_message(msg))


# ---------------------------------------------------------------------------
# S6F11 — Collection Event Report Send
# ---------------------------------------------------------------------------


def test_s6f11_round_trip_single_report():
    """Build → encode → decode → parse → equality with original event."""
    event_in = CollectionEvent(
        dataid=12345,
        ceid=1001,
        reports=[
            CollectionEventReport(
                rptid=1,
                values=[ascii_("WAFER-001"), f8(1.42)],
            )
        ],
    )
    msg = build_s6f11(event_in)
    wire = _round_trip(msg)

    event_out = parse_s6f11(wire)
    assert event_out == event_in


def test_s6f11_round_trip_multiple_reports():
    """Real fab tools commonly attach 3-10 reports per event."""
    event_in = CollectionEvent(
        dataid=999,
        ceid=2002,
        reports=[
            CollectionEventReport(rptid=10, values=[u4(42)]),
            CollectionEventReport(rptid=11, values=[f8(3.14), ascii_("OK")]),
            CollectionEventReport(rptid=12, values=[]),  # empty values list — valid
        ],
    )
    wire = _round_trip(build_s6f11(event_in))
    event_out = parse_s6f11(wire)
    assert event_out == event_in
    assert len(event_out.reports) == 3
    assert event_out.reports[2].values == []  # empty values preserved


def test_s6f11_round_trip_no_reports():
    """Some events fire without attached reports (the CEID itself is
    the signal — e.g. "tool ready"). Empty reports list must round-trip."""
    event_in = CollectionEvent(dataid=1, ceid=42, reports=[])
    wire = _round_trip(build_s6f11(event_in))
    event_out = parse_s6f11(wire)
    assert event_out == event_in


def test_s6f11_wbit_default_is_true():
    """Real fab tools always set Wbit=1 on S6F11 (they expect the host
    to ack with S6F12). The builder defaults to that."""
    msg = build_s6f11(CollectionEvent(dataid=1, ceid=1))
    assert msg.reply_expected is True


def test_parse_s6f11_rejects_wrong_stream():
    """parse_s6f11 must refuse a non-S6F11 input rather than producing
    garbage values."""
    msg = SecsMessage(stream=1, function=1, body=list_([u4(1), u4(2), list_([])]))
    with pytest.raises(GemMessageError, match="expected S6F11"):
        parse_s6f11(msg)


def test_parse_s6f11_rejects_missing_body():
    msg = SecsMessage(stream=6, function=11, body=None)
    with pytest.raises(GemMessageError, match="no body"):
        parse_s6f11(msg)


def test_parse_s6f11_rejects_wrong_body_shape():
    """Body must be L,3 (DATAID, CEID, RPT). L,2 or L,4 → error."""
    # L,2 — missing the RPT list
    msg = SecsMessage(stream=6, function=11, body=list_([u4(1), u4(2)]))
    with pytest.raises(GemMessageError, match=r"L,3"):
        parse_s6f11(msg)


def test_parse_s6f11_rejects_wrong_dataid_type():
    """DATAID must be U4. If a tool sends I4 or ASCII, surface as error."""
    msg = SecsMessage(
        stream=6,
        function=11,
        body=list_([ascii_("not-a-u4"), u4(1), list_([])]),
    )
    with pytest.raises(GemMessageError, match="DATAID"):
        parse_s6f11(msg)


def test_parse_s6f11_rejects_malformed_report_block():
    """Each RPT block must be L,2 (RPTID, V). L,1 or L,3 → error."""
    bad_block = list_([u4(1)])  # missing values
    msg = SecsMessage(
        stream=6,
        function=11,
        body=list_([u4(1), u4(2), list_([bad_block])]),
    )
    with pytest.raises(GemMessageError, match=r"RPT\[0\]"):
        parse_s6f11(msg)


# ---------------------------------------------------------------------------
# S6F12 — Event Report Acknowledge
# ---------------------------------------------------------------------------


def test_build_s6f12_default_acks_with_zero():
    msg = build_s6f12()
    assert msg.stream == 6
    assert msg.function == 12
    assert msg.reply_expected is False
    assert msg.body == SecsItemBinary(value=b"\x00")


def test_build_s6f12_with_refusal_code():
    msg = build_s6f12(ackc6=5)
    assert msg.body == SecsItemBinary(value=b"\x05")


def test_s6f12_round_trip():
    """S6F12 encodes + decodes cleanly through the wire codec."""
    msg_in = build_s6f12(ackc6=0, session_id=0xABCD, system_bytes=42)
    msg_out = _round_trip(msg_in)
    assert msg_out.stream == 6
    assert msg_out.function == 12
    assert msg_out.session_id == 0xABCD
    assert msg_out.system_bytes == 42
    assert msg_out.body == SecsItemBinary(value=b"\x00")


# ---------------------------------------------------------------------------
# S1F3 / S1F4 — status polling
# ---------------------------------------------------------------------------


def test_build_s1f3_with_svids():
    """Body is a flat list of U4 SVIDs."""
    msg = build_s1f3([100, 200, 300])
    assert msg.stream == 1
    assert msg.function == 3
    assert msg.reply_expected is True
    expected_body = list_([u4(100), u4(200), u4(300)])
    assert msg.body == expected_body


def test_build_s1f3_empty_means_all_svids():
    """Empty list of SVIDs is legal — tool returns all of them.

    S1F3 with body L,0 is the canonical "give me everything" query."""
    msg = build_s1f3([])
    assert msg.body == list_([])


def test_s1f3_round_trip():
    msg_in = build_s1f3([42, 1000, 0xFFFF])
    msg_out = _round_trip(msg_in)
    assert msg_out.stream == 1
    assert msg_out.function == 3
    assert msg_out.body == list_([u4(42), u4(1000), u4(0xFFFF)])


def test_parse_s1f4_returns_value_list():
    """S1F4 body is a list of typed SVID values. The parser returns the
    raw SecsItems so the caller can match positionally."""
    msg = SecsMessage(
        stream=1,
        function=4,
        body=list_(
            [
                SecsItemU4(value=[42]),
                f8(3.14),
                ascii_("READY"),
            ]
        ),
    )
    values = parse_s1f4(msg)
    assert len(values) == 3
    assert values[0] == SecsItemU4(value=[42])
    assert values[1] == SecsItemF8(value=[3.14])
    assert values[2] == SecsItemAscii(value="READY")


def test_parse_s1f4_rejects_non_list_body():
    """A tool returning a scalar instead of L,n is a protocol violation."""
    msg = SecsMessage(stream=1, function=4, body=u4(42))
    with pytest.raises(GemMessageError, match="expected SecsItemList"):
        parse_s1f4(msg)


def test_parse_s1f4_rejects_wrong_stream():
    msg = SecsMessage(stream=1, function=2, body=list_([]))
    with pytest.raises(GemMessageError, match="expected S1F4"):
        parse_s1f4(msg)


# ---------------------------------------------------------------------------
# S5F1 / S5F2 — alarms
# ---------------------------------------------------------------------------


def test_alarm_is_set_flag():
    """Bit 7 of ALCD = 1 means alarm is currently active."""
    assert Alarm(alcd=0x80, alid=1, altx="").is_set is True
    assert Alarm(alcd=0x00, alid=1, altx="").is_set is False
    # Severity bits set but set/clear bit clear → cleared
    assert Alarm(alcd=0x04, alid=1, altx="").is_set is False


def test_alarm_severity_strips_set_bit():
    """severity is bits 6-0 of ALCD — strips off the set/clear flag."""
    assert Alarm(alcd=0x84, alid=1, altx="").severity == 4  # set + severity 4
    assert Alarm(alcd=0x04, alid=1, altx="").severity == 4  # cleared + severity 4


def test_build_s5f1_then_parse_round_trip():
    """A chamber-pressure-out-of-range alarm: ALCD = 0x84 (set, major
    severity), ALID = 1001, ALTX = "CHAMBER PRESSURE LOW"."""
    alarm_in = Alarm(alcd=0x84, alid=1001, altx="CHAMBER PRESSURE LOW")
    msg = build_s5f1(alarm_in)
    wire = _round_trip(msg)
    alarm_out = parse_s5f1(wire)
    assert alarm_out == alarm_in
    assert alarm_out.is_set is True
    assert alarm_out.severity == 4


def test_parse_s5f1_alarm_cleared():
    """An alarm-cleared notification has ALCD bit 7 = 0."""
    alarm_in = Alarm(alcd=0x04, alid=1001, altx="CHAMBER PRESSURE LOW")
    wire = _round_trip(build_s5f1(alarm_in))
    alarm_out = parse_s5f1(wire)
    assert alarm_out.is_set is False
    assert alarm_out.alid == 1001


def test_parse_s5f1_rejects_wrong_stream():
    msg = SecsMessage(stream=5, function=2, body=list_([]))
    with pytest.raises(GemMessageError, match="expected S5F1"):
        parse_s5f1(msg)


def test_parse_s5f1_rejects_wrong_body_shape():
    """L,2 instead of L,3 → error."""
    msg = SecsMessage(
        stream=5,
        function=1,
        body=list_([binary(b"\x80"), u4(1)]),
    )
    with pytest.raises(GemMessageError, match=r"L,3"):
        parse_s5f1(msg)


def test_parse_s5f1_rejects_multi_byte_alcd():
    """ALCD must be exactly 1 byte. Tools sometimes mistakenly send
    a multi-byte binary; surface it as an error rather than guess."""
    msg = SecsMessage(
        stream=5,
        function=1,
        body=list_([binary(b"\x80\x00"), u4(1), ascii_("X")]),
    )
    with pytest.raises(GemMessageError, match="ALCD should be 1 byte"):
        parse_s5f1(msg)


def test_build_s5f2_default_acks_with_zero():
    msg = build_s5f2()
    assert msg.stream == 5
    assert msg.function == 2
    assert msg.reply_expected is False
    assert msg.body == SecsItemBinary(value=b"\x00")


def test_build_s5f2_with_refusal_code():
    msg = build_s5f2(ackc5=1)
    assert msg.body == SecsItemBinary(value=b"\x01")


def test_s5f2_round_trip():
    msg_in = build_s5f2(ackc5=0, session_id=1, system_bytes=7)
    msg_out = _round_trip(msg_in)
    assert msg_out.stream == 5
    assert msg_out.function == 2
    assert msg_out.session_id == 1
    assert msg_out.system_bytes == 7


# ---------------------------------------------------------------------------
# Header plumbing — session_id and system_bytes pass through
# ---------------------------------------------------------------------------


def test_builders_preserve_session_and_system_bytes():
    """All four builders should accept session_id + system_bytes and
    preserve them in the SecsMessage so transport layer threading
    (request/reply matching) works."""
    sid, sb = 0xABCD, 0xDEADBEEF
    for builder, args in (
        (build_s6f11, (CollectionEvent(dataid=1, ceid=1),)),
        (build_s6f12, (0,)),
        (build_s1f3, ([42],)),
        (build_s5f2, (0,)),
    ):
        msg = builder(*args, session_id=sid, system_bytes=sb)
        assert msg.session_id == sid
        assert msg.system_bytes == sb


# ---------------------------------------------------------------------------
# Realistic end-to-end scenario
# ---------------------------------------------------------------------------


def test_realistic_die_tested_event():
    """A wafer-fab tool fires CEID 1001 = "die tested" after each die.
    The event carries one report (RPTID 1) with three values:
      - wafer_id (ASCII)
      - die_x (U2)
      - die_y (U2)
      - measured_vth (F8)

    Verifies the whole codec + GEM helper stack on a realistic message."""
    event_in = CollectionEvent(
        dataid=42,
        ceid=1001,
        reports=[
            CollectionEventReport(
                rptid=1,
                values=[
                    ascii_("LOT-XYZ-W12"),
                    SecsItemU2(value=[15]),
                    SecsItemU2(value=[23]),
                    f8(1.4523),
                ],
            )
        ],
    )

    # Tool builds + sends
    s6f11 = build_s6f11(event_in, session_id=1, system_bytes=1000)
    wire = encode_message(s6f11)

    # Host receives the bytes off the wire, parses
    received = decode_message(wire)
    assert received.stream == 6
    assert received.function == 11
    assert received.reply_expected is True
    assert received.system_bytes == 1000

    parsed_event = parse_s6f11(received)
    assert parsed_event.ceid == 1001
    assert len(parsed_event.reports) == 1
    rpt = parsed_event.reports[0]
    assert rpt.rptid == 1
    assert rpt.values[0] == SecsItemAscii(value="LOT-XYZ-W12")
    assert rpt.values[3] == SecsItemF8(value=[1.4523])

    # Host acknowledges with mirrored system_bytes (per HSMS convention)
    ack = build_s6f12(ackc6=0, session_id=1, system_bytes=1000)
    ack_wire = encode_message(ack)
    received_ack = decode_message(ack_wire)
    assert received_ack.system_bytes == 1000
    assert received_ack.body == SecsItemBinary(value=b"\x00")

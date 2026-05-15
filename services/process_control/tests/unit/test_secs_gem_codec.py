"""SECS-II / HSMS codec tests.

Strategy mirrors the STDF parser tests: synthesize bytes via the
encoder, parse them back, assert the round-trip. A handful of
hand-rolled byte strings catch encoder-correctness bugs that
write→parse→write wouldn't see (the format byte is the most
fiddly thing).

Coverage targets:
  - Each item type encode + round-trip (single + multi-element where
    applicable)
  - Format-byte layout (top 6 bits = code, bottom 2 = length-byte count)
  - Nested lists
  - Empty list, empty string, empty binary, empty primitive vector
  - 2-byte and 3-byte length prefixes (large items)
  - Full HSMS-framed messages: header round-trip, body item tree
  - Wbit (reply_expected) round-trip
  - Reply vs primary helpers
  - Real SECS-II messages from the SEMI E5 standard: S1F13 (Are You
    There Request), S6F11 (Event Report), S1F1 (header-only)
  - Error surfaces: truncated buffer, wrong length prefix, garbage
    format byte
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.protocols.secs_gem import (  # noqa: E402
    FMT_ASCII,
    FMT_LIST,
    FMT_U4,
    HSMS_DATA,
    HSMS_LINKTEST_REQ,
    HSMS_SELECT_REQ,
    SecsDecodeError,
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
    SecsItemRaw,
    SecsItemU1,
    SecsItemU2,
    SecsItemU4,
    SecsItemU8,
    SecsMessage,
    ascii_,
    binary,
    boolean,
    decode_item,
    decode_message,
    encode_message,
    f4,
    f8,
    is_primary,
    is_reply,
    list_,
    pack_item_header,
    sxfy,
    u1,
    u2,
    u4,
)

# ---------------------------------------------------------------------------
# Format-byte layout — the bit-fiddly part
# ---------------------------------------------------------------------------


def test_pack_item_header_one_byte_length():
    """ASCII 'HELLO' (5 bytes): format code 16, length-byte count 1.
    Format byte = (16 << 2) | 1 = 0x41."""
    header = pack_item_header(FMT_ASCII, 5)
    assert header[0] == 0x41
    assert header[1] == 5
    assert len(header) == 2


def test_pack_item_header_two_byte_length():
    """ASCII string with 300 bytes: length needs 2 bytes (300 > 255).
    Format byte = (16 << 2) | 2 = 0x42; length bytes = 0x012C (300)."""
    header = pack_item_header(FMT_ASCII, 300)
    assert header[0] == 0x42
    assert header[1:] == struct.pack(">H", 300)


def test_pack_item_header_three_byte_length():
    """Body length > 65535 needs 3 length bytes."""
    header = pack_item_header(FMT_ASCII, 100_000)
    assert header[0] == (16 << 2) | 3  # 0x43
    expected_len_bytes = bytes([(100_000 >> 16) & 0xFF, (100_000 >> 8) & 0xFF, 100_000 & 0xFF])
    assert header[1:] == expected_len_bytes


def test_pack_item_header_rejects_negative():
    with pytest.raises(ValueError, match="non-negative"):
        pack_item_header(FMT_ASCII, -1)


def test_pack_item_header_rejects_overflow():
    """Body length > 2^24-1 can't fit in 3 length bytes."""
    with pytest.raises(ValueError, match="24-bit max"):
        pack_item_header(FMT_ASCII, 2**24)


# ---------------------------------------------------------------------------
# ASCII
# ---------------------------------------------------------------------------


def test_ascii_round_trip():
    item = ascii_("HELLO")
    encoded = item.encode()
    assert encoded == b"\x41\x05HELLO"
    decoded, consumed = decode_item(encoded)
    assert decoded == SecsItemAscii(value="HELLO")
    assert consumed == len(encoded)


def test_ascii_empty_string():
    item = ascii_("")
    encoded = item.encode()
    # Format byte for ASCII with 1 length byte + length 0.
    assert encoded == b"\x41\x00"
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemAscii(value="")


def test_ascii_long_string_uses_two_byte_length():
    """A 1000-char ASCII forces 2-byte length encoding."""
    long_str = "X" * 1000
    item = ascii_(long_str)
    encoded = item.encode()
    assert encoded[0] == 0x42  # 1-length-byte-count=2
    assert encoded[1:3] == struct.pack(">H", 1000)
    decoded, consumed = decode_item(encoded)
    assert decoded.value == long_str
    assert consumed == len(encoded)


# ---------------------------------------------------------------------------
# Unsigned ints — U1/U2/U4/U8
# ---------------------------------------------------------------------------


def test_u4_single_element_round_trip():
    item = u4(12345)
    encoded = item.encode()
    # U4 format code 44 (0o54). 1-length-byte-count=1.
    # Format byte = (44 << 2) | 1 = 0xB1. Length byte = 4. Body = 0x00003039 (12345).
    assert encoded[0] == 0xB1
    assert encoded[1] == 4
    assert encoded[2:] == struct.pack(">I", 12345)
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemU4(value=[12345])


def test_u4_multi_element_array():
    """SECS-II primitives can carry multiple elements in one item —
    the body is N * elem_size bytes. U4 of [1, 2, 3] = 12 body bytes."""
    item = u4([1, 2, 3])
    encoded = item.encode()
    assert encoded[1] == 12  # body length
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemU4(value=[1, 2, 3])


def test_u1_full_range():
    """U1 covers 0-255. Verify both endpoints round-trip."""
    item = u1([0, 127, 255])
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemU1(value=[0, 127, 255])


def test_u2_big_endian_byte_order():
    """U2 of 0x1234 must encode as `12 34`, not `34 12` — SECS is
    big-endian on the wire."""
    item = u2(0x1234)
    encoded = item.encode()
    # Header: 2 bytes; body: 0x12 0x34 (big-endian).
    assert encoded[-2:] == b"\x12\x34"


def test_u8_round_trip():
    item = SecsItemU8(value=[1, 2**63 - 1])
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemU8(value=[1, 2**63 - 1])


def test_empty_primitive_vector_encodes_just_header():
    """U4 with empty value list → header with length 0, no body."""
    item = SecsItemU4(value=[])
    encoded = item.encode()
    assert encoded == bytes([0xB1, 0]) or encoded == bytes([(FMT_U4 << 2) | 1, 0])
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemU4(value=[])


# ---------------------------------------------------------------------------
# Signed ints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls,values",
    [
        (SecsItemI1, [-128, 0, 127]),
        (SecsItemI2, [-32768, 0, 32767]),
        (SecsItemI4, [-(2**31), 0, 2**31 - 1]),
        (SecsItemI8, [-(2**63), 0, 2**63 - 1]),
    ],
)
def test_signed_int_full_range_round_trip(cls, values):
    """Each signed type round-trips its min, zero, and max values."""
    item = cls(value=values)
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    assert decoded == item


# ---------------------------------------------------------------------------
# Floats
# ---------------------------------------------------------------------------


def test_f4_round_trip():
    item = f4([0.0, 1.5, -2.25])
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    # F4 is single precision — exact comparison only works for values
    # representable in 32 bits. The values above are.
    assert decoded == SecsItemF4(value=[0.0, 1.5, -2.25])


def test_f8_round_trip_preserves_double_precision():
    """F8 round-trips bit-exact for double-precision values."""
    item = f8([3.141592653589793, -0.1, 1e100, -1e-100])
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    assert decoded == item


# ---------------------------------------------------------------------------
# Binary + boolean
# ---------------------------------------------------------------------------


def test_binary_round_trip():
    item = binary(b"\x00\x01\x02\xff")
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemBinary(value=b"\x00\x01\x02\xff")


def test_boolean_round_trip():
    item = boolean([True, False, True])
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemBoolean(value=[True, False, True])


def test_boolean_scalar_convenience():
    """boolean(True) → single-element list, not a scalar."""
    item = boolean(True)
    assert item == SecsItemBoolean(value=[True])


# ---------------------------------------------------------------------------
# Lists — nesting
# ---------------------------------------------------------------------------


def test_empty_list_round_trip():
    item = list_([])
    encoded = item.encode()
    # Format code for List = 0. Format byte = (0 << 2) | 1 = 0x01. Length = 0.
    assert encoded == b"\x01\x00"
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemList(items=[])


def test_flat_list_round_trip():
    item = list_([ascii_("A"), u4(1), f8(2.5)])
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    assert decoded == SecsItemList(
        items=[
            SecsItemAscii(value="A"),
            SecsItemU4(value=[1]),
            SecsItemF8(value=[2.5]),
        ]
    )


def test_deeply_nested_list_round_trip():
    """4-deep nested lists — the kind S6F11 (Event Report Send) uses."""
    item = list_([list_([list_([list_([ascii_("DEEP")])])])])
    encoded = item.encode()
    decoded, _ = decode_item(encoded)
    assert decoded == item


def test_list_length_field_counts_items_not_bytes():
    """L's length field is the *count* of nested items, not the byte
    size of the body. Caught the most subtle codec bug if it didn't
    work — list-of-3-strings would underflow the buffer."""
    item = list_([ascii_("A"), ascii_("BB"), ascii_("CCC")])
    encoded = item.encode()
    # Header: [fmt=0x01][length=3]. Then three sub-items follow.
    assert encoded[0] == 0x01
    assert encoded[1] == 3


# ---------------------------------------------------------------------------
# Unknown format code passes through
# ---------------------------------------------------------------------------


def test_unknown_format_preserved_as_raw():
    """A JIS-8 (J) item encountered in a message must surface as
    SecsItemRaw rather than failing — partial parsing is more useful
    than refusing to read."""
    # Build a fake item with format code 0o21 (JIS-8) and 5 bytes of body.
    fake_jis = bytes([(0o21 << 2) | 1, 5]) + b"\x88\x99\xAA\xBB\xCC"
    decoded, consumed = decode_item(fake_jis)
    assert isinstance(decoded, SecsItemRaw)
    assert decoded.format_code == 0o21
    assert decoded.raw_body == b"\x88\x99\xAA\xBB\xCC"
    assert consumed == 7


def test_unknown_format_round_trip_is_bytewise_identical():
    """Round-trip via SecsItemRaw preserves bytes exactly — even
    unknown items survive an encode/decode cycle."""
    original = bytes([(0o21 << 2) | 1, 3]) + b"\xAA\xBB\xCC"
    decoded, _ = decode_item(original)
    re_encoded = decoded.encode()
    assert re_encoded == original


# ---------------------------------------------------------------------------
# Decoder error surfaces
# ---------------------------------------------------------------------------


def test_decode_truncated_header_raises():
    """Buffer too short for the format byte + length bytes must raise."""
    with pytest.raises(SecsDecodeError, match="too short"):
        decode_item(b"\x41")  # ASCII fmt byte, but no length byte


def test_decode_body_overrun_raises():
    """Header claims more body bytes than remain in the buffer."""
    bad = b"\x41\x10HELLO"  # ASCII, claims 16 bytes of body but only 5 follow
    with pytest.raises(SecsDecodeError, match="overruns"):
        decode_item(bad)


def test_decode_misaligned_primitive_raises():
    """U4 claims 5 bytes of body — not a multiple of 4."""
    bad = b"\xB1\x05" + b"\x00" * 5
    with pytest.raises(SecsDecodeError, match="multiple of element size"):
        decode_item(bad)


# ---------------------------------------------------------------------------
# Message-level HSMS framing
# ---------------------------------------------------------------------------


def test_message_header_round_trip():
    """SecsMessage header fields round-trip: stream, function, Wbit,
    session_id, system_bytes, s_type."""
    msg_in = SecsMessage(
        stream=6,
        function=11,
        reply_expected=True,
        body=list_([u4(1001), u4(42)]),
        session_id=0xABCD,
        system_bytes=0xDEADBEEF,
        s_type=HSMS_DATA,
    )
    encoded = encode_message(msg_in)
    decoded = decode_message(encoded)

    assert decoded.stream == 6
    assert decoded.function == 11
    assert decoded.reply_expected is True
    assert decoded.session_id == 0xABCD
    assert decoded.system_bytes == 0xDEADBEEF
    assert decoded.s_type == HSMS_DATA
    # Body matches.
    assert decoded.body == list_([u4(1001), u4(42)])


def test_message_with_no_body_round_trip():
    """Header-only message (e.g. S1F13 with no payload, Linktest.req)."""
    msg = SecsMessage(stream=1, function=13, reply_expected=True)
    encoded = encode_message(msg)
    # Total frame: 4 (length prefix) + 10 (header) + 0 (body) = 14 bytes.
    assert len(encoded) == 14
    decoded = decode_message(encoded)
    assert decoded.body is None
    assert decoded.stream == 1
    assert decoded.function == 13
    assert decoded.reply_expected is True


def test_message_length_prefix_covers_header_plus_body():
    msg = SecsMessage(
        stream=1,
        function=2,
        body=ascii_("ABC"),
    )
    encoded = encode_message(msg)
    declared = struct.unpack(">I", encoded[:4])[0]
    # 10-byte header + ascii(ABC) which encodes to 0x41 0x03 'A' 'B' 'C' = 5 bytes.
    assert declared == 15
    assert len(encoded) == 19  # 4 (prefix) + 15


def test_decode_rejects_length_mismatch():
    """A length prefix that disagrees with the buffer size must raise."""
    msg = SecsMessage(stream=1, function=1)
    encoded = encode_message(msg)
    # Truncate the buffer by one byte.
    with pytest.raises(SecsDecodeError, match="does not match buffer size"):
        decode_message(encoded[:-1])


def test_decode_rejects_short_length():
    """Declared length < 10 (smaller than HSMS header) is corrupt."""
    bad = struct.pack(">I", 5) + b"\x00" * 5
    with pytest.raises(SecsDecodeError, match="less than 10-byte"):
        decode_message(bad)


def test_decode_rejects_buffer_too_short():
    with pytest.raises(SecsDecodeError, match="length prefix"):
        decode_message(b"\x00")


def test_message_stream_out_of_range_raises():
    """SECS-II streams are 7-bit values (0-127). 128 is invalid."""
    with pytest.raises(ValueError, match="stream"):
        SecsMessage(stream=128, function=1)


def test_message_function_out_of_range_raises():
    with pytest.raises(ValueError, match="function"):
        SecsMessage(stream=1, function=200)


# ---------------------------------------------------------------------------
# HSMS control messages — link-state plumbing
# ---------------------------------------------------------------------------


def test_select_req_round_trip():
    """HSMS Select.req — opens the session. No SECS body, just the
    HSMS header with s_type = SELECT_REQ."""
    msg = SecsMessage(stream=0, function=0, s_type=HSMS_SELECT_REQ, system_bytes=42)
    encoded = encode_message(msg)
    decoded = decode_message(encoded)
    assert decoded.s_type == HSMS_SELECT_REQ
    assert decoded.body is None
    assert decoded.system_bytes == 42


def test_linktest_req_round_trip():
    """HSMS Linktest.req — heartbeat keepalive. Same shape as Select.req
    with different s_type."""
    msg = SecsMessage(stream=0, function=0, s_type=HSMS_LINKTEST_REQ)
    encoded = encode_message(msg)
    decoded = decode_message(encoded)
    assert decoded.s_type == HSMS_LINKTEST_REQ


# ---------------------------------------------------------------------------
# Reply/primary helpers — odd vs even function numbers
# ---------------------------------------------------------------------------


def test_is_primary_for_odd_function():
    msg = SecsMessage(stream=1, function=13)
    assert is_primary(msg) is True
    assert is_reply(msg) is False


def test_is_reply_for_even_function():
    msg = SecsMessage(stream=1, function=14)
    assert is_reply(msg) is True
    assert is_primary(msg) is False


def test_sxfy_label():
    """The "SnFm" label is what fab logs / debug output use."""
    assert sxfy(SecsMessage(stream=6, function=11)) == "S6F11"
    assert sxfy(SecsMessage(stream=1, function=1)) == "S1F1"


# ---------------------------------------------------------------------------
# Realistic SEMI E5 messages
# ---------------------------------------------------------------------------


def test_s1f13_are_you_there_request_round_trip():
    """S1F13 — "Are You There Request". Common heartbeat-style message.
    Carries a list of (MDLN, SOFTREV) ASCII strings; or empty for ping.
    """
    msg = SecsMessage(
        stream=1,
        function=13,
        reply_expected=True,
        body=list_([]),
        session_id=1,
        system_bytes=1,
    )
    encoded = encode_message(msg)
    decoded = decode_message(encoded)
    assert decoded.stream == 1
    assert decoded.function == 13
    assert decoded.reply_expected is True
    assert decoded.body == list_([])


def test_s6f11_event_report_send_round_trip():
    """S6F11 — Event Report Send. The workhorse data-collection message.

    Body shape per SEMI E5: L,3
                              <DATAID>     U4
                              <CEID>       U4
                              <RPT>        L,n of L,2 <RPTID U4> <V (varies)>

    Example: report event 1001 with a single report "Vth = 1.42 V"."""
    # Use F8 for the measurement value so the round-trip is bit-exact —
    # F4 single precision rounds 1.42 to 1.4199999... which would defeat
    # the equality check (the codec is correct; it's the test that
    # can't compare floats with naive ==).
    body = list_(
        [
            u4(12345),  # DATAID
            u4(1001),  # CEID
            list_(
                [
                    list_(
                        [
                            u4(1),  # RPTID
                            list_(
                                [
                                    ascii_("VTH"),
                                    f8(1.42),
                                ]
                            ),
                        ]
                    )
                ]
            ),
        ]
    )
    msg = SecsMessage(stream=6, function=11, reply_expected=True, body=body)
    encoded = encode_message(msg)
    decoded = decode_message(encoded)
    assert decoded.body == body


def test_s1f1_header_only_message():
    """S1F1 — Are You There Request, header-only variant. Confirms
    no-body messages frame correctly (zero body bytes after header)."""
    msg = SecsMessage(stream=1, function=1, reply_expected=True)
    encoded = encode_message(msg)
    declared = struct.unpack(">I", encoded[:4])[0]
    assert declared == 10  # header only
    decoded = decode_message(encoded)
    assert decoded.body is None

"""SECS-II data-item types — the building blocks of every SECS message.

SECS-II (SEMI E5) defines a tiny typed value system that every fab
tool uses to exchange data. A message body is one item, which may
be a primitive (ASCII string, U4 integer, F8 float, ...) or a List
(L) of items. Lists nest arbitrarily, so a message body is really
a tree of items.

Wire format
-----------
Every item starts with a 1-byte format-info header followed by 1–3
bytes of length-of-body. The format-info byte is laid out as:

    bits 7-2: format code (6 bits)  — identifies the type
    bits 1-0: length-byte count (2 bits) — 1, 2, or 3 bytes follow
              encoding the length of the value-bytes that follow

Format codes (the canonical octal-friendly numbering from SEMI E5):

    0o00 (0)  → L (list); length-bytes give item count, NOT bytes
    0o10 (8)  → B (binary)
    0o11 (9)  → BOOLEAN
    0o20 (16) → A (ASCII string)
    0o21 (17) → J (JIS-8 string)
    0o22 (18) → C2 (2-byte chars; UTF-16 in modern usage)
    0o30 (24) → I8 (signed 8-byte int)
    0o31 (25) → I1
    0o32 (26) → I2
    0o34 (28) → I4
    0o40 (32) → F8 (8-byte float)
    0o44 (36) → F4 (4-byte float)
    0o50 (40) → U8
    0o51 (41) → U1
    0o52 (42) → U2
    0o54 (44) → U4

All multi-byte primitives are big-endian on the wire (SECS-II is a
network-byte-order protocol, predating little-endian dominance).

What this module provides
-------------------------
- A `SecsItem` ABC with `encode()` returning bytes.
- Concrete types for the codes the platform's tools actually use:
  L, A, B, BOOLEAN, U1/U2/U4/U8, I1/I2/I4/I8, F4/F8.
- `decode_item(bytes, offset=0)` that returns `(item, bytes_consumed)`.
- Helpers `pack_item_header(format_code, length)` and the format-code
  constants for callers who want to introspect.

What's NOT in this module
-------------------------
- J (JIS-8 string) — Japanese-only equipment, not in the platform's
  target customer set. Decoder skips J payloads as a typed pass-through
  via `SecsItemRaw` so messages containing J don't fail to parse.
- C2 (UTF-16) — same: rare; parse as raw bytes.
- Vector / multi-element arrays for the primitive types. The spec
  allows e.g. U4[3] as "three U4s in one item" via the length field.
  Modeled here: the primitive `value` is a list when the item carries
  multiple elements, a scalar when it carries one. ASCII / BOOLEAN /
  List are always sequences (or atomic in L's case).
"""

from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple, Union

# Format codes — 6-bit values shifted into the upper 6 bits of the
# format-info byte. See module docstring for the mapping.
FMT_LIST = 0o00
FMT_BINARY = 0o10
FMT_BOOLEAN = 0o11
FMT_ASCII = 0o20
FMT_JIS8 = 0o21
FMT_C2 = 0o22
FMT_I8 = 0o30
FMT_I1 = 0o31
FMT_I2 = 0o32
FMT_I4 = 0o34
FMT_F8 = 0o40
FMT_F4 = 0o44
FMT_U8 = 0o50
FMT_U1 = 0o51
FMT_U2 = 0o52
FMT_U4 = 0o54


class SecsDecodeError(Exception):
    """Raised when a byte stream is malformed in a way the codec can't
    recover from — bad format code, truncated length field, body length
    overruns the buffer, etc."""


# ---------------------------------------------------------------------------
# Header encoding / decoding (the 1 + 1-3 byte prefix on every item)
# ---------------------------------------------------------------------------


def pack_item_header(format_code: int, body_length: int) -> bytes:
    """Build the format-info byte + length bytes for an item.

    `body_length` is the count of body bytes for primitives, or the
    count of *child items* for L. The spec lets us pick 1, 2, or 3
    length bytes; we pick the smallest that fits — most items are
    short, so 1 byte is the common case.
    """
    if body_length < 0:
        raise ValueError(f"body_length must be non-negative, got {body_length}")
    if body_length <= 0xFF:
        return bytes([(format_code << 2) | 1, body_length])
    if body_length <= 0xFFFF:
        return bytes([(format_code << 2) | 2, (body_length >> 8) & 0xFF, body_length & 0xFF])
    if body_length <= 0xFFFFFF:
        return bytes(
            [
                (format_code << 2) | 3,
                (body_length >> 16) & 0xFF,
                (body_length >> 8) & 0xFF,
                body_length & 0xFF,
            ]
        )
    raise ValueError(f"body_length {body_length} exceeds 24-bit max")


def _parse_item_header(buf: bytes, offset: int) -> Tuple[int, int, int]:
    """Read the format-info + length bytes at `offset`. Returns
    `(format_code, body_length, header_bytes_consumed)`.

    Raises `SecsDecodeError` on truncated header or invalid format byte."""
    if offset >= len(buf):
        raise SecsDecodeError(f"buffer too short for item header at offset {offset}")
    fmt_byte = buf[offset]
    format_code = (fmt_byte >> 2) & 0x3F
    num_len_bytes = fmt_byte & 0x03
    if num_len_bytes == 0:
        # Spec disallows 0; some implementations emit it by mistake.
        # Treat as 1 to be permissive, but raise if even that doesn't fit.
        num_len_bytes = 1
    if offset + 1 + num_len_bytes > len(buf):
        raise SecsDecodeError(
            f"buffer too short for item length bytes "
            f"(need {num_len_bytes} after fmt byte at {offset})"
        )
    body_length = 0
    for i in range(num_len_bytes):
        body_length = (body_length << 8) | buf[offset + 1 + i]
    return format_code, body_length, 1 + num_len_bytes


# ---------------------------------------------------------------------------
# SecsItem base
# ---------------------------------------------------------------------------


class SecsItem(ABC):
    """One SECS-II value — primitive or list. Subclasses implement encode().

    Equality + repr are auto-generated via @dataclass on each concrete
    type; the base class only defines the encode contract."""

    @abstractmethod
    def encode(self) -> bytes:
        """Return the wire bytes for this item (header + body)."""


# ---------------------------------------------------------------------------
# Primitive types
# ---------------------------------------------------------------------------


def _encode_primitive_vector(
    format_code: int,
    fmt_char: str,
    elem_size: int,
    values: List[Any],
) -> bytes:
    """Shared encoder for the fixed-width numeric primitives.

    `fmt_char` is the struct format char for one element (`'B'` for U1,
    `'>I'` for big-endian U4, etc.). `elem_size` lets us compute the
    body-length header without re-introspecting struct.
    """
    body_length = len(values) * elem_size
    header = pack_item_header(format_code, body_length)
    if not values:
        return header
    body = b"".join(struct.pack(fmt_char, v) for v in values)
    return header + body


def _decode_primitive_vector(buf: bytes, body_length: int, fmt_char: str, elem_size: int) -> list:
    """Unpack `body_length // elem_size` elements from `buf`."""
    if body_length % elem_size != 0:
        raise SecsDecodeError(
            f"primitive body length {body_length} not a multiple of element size {elem_size}"
        )
    count = body_length // elem_size
    return [
        struct.unpack(fmt_char, buf[i * elem_size : (i + 1) * elem_size])[0] for i in range(count)
    ]


@dataclass
class SecsItemAscii(SecsItem):
    """A — ASCII text. Stored as a single Python str."""

    value: str

    def encode(self) -> bytes:
        body = self.value.encode("ascii", errors="replace")
        return pack_item_header(FMT_ASCII, len(body)) + body


@dataclass
class SecsItemBinary(SecsItem):
    """B — opaque binary blob."""

    value: bytes

    def encode(self) -> bytes:
        return pack_item_header(FMT_BINARY, len(self.value)) + self.value


@dataclass
class SecsItemBoolean(SecsItem):
    """BOOLEAN — list of booleans, encoded one byte per element (00 / 01).

    Most messages use a single-element boolean; we model it as a list
    for spec compliance + so callers can pass [True, False, ...] when
    needed."""

    value: List[bool]

    def encode(self) -> bytes:
        body = bytes(0x01 if v else 0x00 for v in self.value)
        return pack_item_header(FMT_BOOLEAN, len(body)) + body


@dataclass
class _UIntItem(SecsItem):
    """Internal base for U1/U2/U4/U8. Each subclass overrides the format
    code and struct char; the encode logic is shared."""

    value: List[int]  # always a list — single-element is just len=1
    _format_code: int = field(init=False, default=0)
    _struct_char: str = field(init=False, default="")
    _elem_size: int = field(init=False, default=0)

    def encode(self) -> bytes:
        return _encode_primitive_vector(
            self._format_code, self._struct_char, self._elem_size, self.value
        )


@dataclass
class SecsItemU1(_UIntItem):
    """U1 — unsigned 1-byte int (0-255). `value` is a list."""

    _format_code: int = field(init=False, default=FMT_U1)
    _struct_char: str = field(init=False, default=">B")
    _elem_size: int = field(init=False, default=1)


@dataclass
class SecsItemU2(_UIntItem):
    """U2 — unsigned 2-byte int (big-endian, 0-65535)."""

    _format_code: int = field(init=False, default=FMT_U2)
    _struct_char: str = field(init=False, default=">H")
    _elem_size: int = field(init=False, default=2)


@dataclass
class SecsItemU4(_UIntItem):
    """U4 — unsigned 4-byte int. The workhorse for DATAID, CEID, RPTID
    in collection-event-report messages."""

    _format_code: int = field(init=False, default=FMT_U4)
    _struct_char: str = field(init=False, default=">I")
    _elem_size: int = field(init=False, default=4)


@dataclass
class SecsItemU8(_UIntItem):
    """U8 — unsigned 8-byte int. Rare; used for high-resolution timestamps."""

    _format_code: int = field(init=False, default=FMT_U8)
    _struct_char: str = field(init=False, default=">Q")
    _elem_size: int = field(init=False, default=8)


@dataclass
class _IntItem(SecsItem):
    """Internal base for I1/I2/I4/I8."""

    value: List[int]
    _format_code: int = field(init=False, default=0)
    _struct_char: str = field(init=False, default="")
    _elem_size: int = field(init=False, default=0)

    def encode(self) -> bytes:
        return _encode_primitive_vector(
            self._format_code, self._struct_char, self._elem_size, self.value
        )


@dataclass
class SecsItemI1(_IntItem):
    _format_code: int = field(init=False, default=FMT_I1)
    _struct_char: str = field(init=False, default=">b")
    _elem_size: int = field(init=False, default=1)


@dataclass
class SecsItemI2(_IntItem):
    _format_code: int = field(init=False, default=FMT_I2)
    _struct_char: str = field(init=False, default=">h")
    _elem_size: int = field(init=False, default=2)


@dataclass
class SecsItemI4(_IntItem):
    _format_code: int = field(init=False, default=FMT_I4)
    _struct_char: str = field(init=False, default=">i")
    _elem_size: int = field(init=False, default=4)


@dataclass
class SecsItemI8(_IntItem):
    _format_code: int = field(init=False, default=FMT_I8)
    _struct_char: str = field(init=False, default=">q")
    _elem_size: int = field(init=False, default=8)


@dataclass
class SecsItemF4(SecsItem):
    """F4 — 4-byte float (single precision, big-endian)."""

    value: List[float]

    def encode(self) -> bytes:
        return _encode_primitive_vector(FMT_F4, ">f", 4, self.value)


@dataclass
class SecsItemF8(SecsItem):
    """F8 — 8-byte float (double precision). Used for measurement traces."""

    value: List[float]

    def encode(self) -> bytes:
        return _encode_primitive_vector(FMT_F8, ">d", 8, self.value)


@dataclass
class SecsItemList(SecsItem):
    """L — list of nested items.

    The header's body_length field encodes *item count*, not byte count.
    Nested items each carry their own headers.
    """

    items: List[SecsItem]

    def encode(self) -> bytes:
        header = pack_item_header(FMT_LIST, len(self.items))
        return header + b"".join(item.encode() for item in self.items)


@dataclass
class SecsItemRaw(SecsItem):
    """Pass-through for format codes the decoder doesn't model (J, C2, ...).

    Preserves the original bytes so a downstream consumer can still
    look at them, and re-encoding round-trips byte-for-byte."""

    format_code: int
    raw_body: bytes

    def encode(self) -> bytes:
        return pack_item_header(self.format_code, len(self.raw_body)) + self.raw_body


# ---------------------------------------------------------------------------
# Decoder dispatch
# ---------------------------------------------------------------------------

# Primitive (non-list) decoders: format_code → (constructor, struct_char, elem_size)
_PRIMITIVE_DECODERS = {
    FMT_U1: (SecsItemU1, ">B", 1),
    FMT_U2: (SecsItemU2, ">H", 2),
    FMT_U4: (SecsItemU4, ">I", 4),
    FMT_U8: (SecsItemU8, ">Q", 8),
    FMT_I1: (SecsItemI1, ">b", 1),
    FMT_I2: (SecsItemI2, ">h", 2),
    FMT_I4: (SecsItemI4, ">i", 4),
    FMT_I8: (SecsItemI8, ">q", 8),
    FMT_F4: (SecsItemF4, ">f", 4),
    FMT_F8: (SecsItemF8, ">d", 8),
}


def decode_item(buf: bytes, offset: int = 0) -> Tuple[SecsItem, int]:
    """Decode one item starting at `offset`. Returns `(item, bytes_consumed)`.

    `bytes_consumed` includes the header + body so the caller can
    advance `offset += bytes_consumed` for the next item (used by
    list decoding)."""
    format_code, body_length, header_bytes = _parse_item_header(buf, offset)
    body_start = offset + header_bytes

    if format_code == FMT_LIST:
        # body_length is the *count* of nested items, not bytes.
        cursor = body_start
        items: List[SecsItem] = []
        for _ in range(body_length):
            child, consumed = decode_item(buf, cursor)
            items.append(child)
            cursor += consumed
        return SecsItemList(items=items), cursor - offset

    # Non-list: body_length is in bytes.
    if body_start + body_length > len(buf):
        raise SecsDecodeError(
            f"primitive body overruns buffer: needed {body_length} from {body_start}, "
            f"have {len(buf) - body_start}"
        )
    body = buf[body_start : body_start + body_length]
    consumed = header_bytes + body_length

    if format_code == FMT_ASCII:
        return SecsItemAscii(value=body.decode("ascii", errors="replace")), consumed
    if format_code == FMT_BINARY:
        return SecsItemBinary(value=body), consumed
    if format_code == FMT_BOOLEAN:
        return SecsItemBoolean(value=[b != 0 for b in body]), consumed
    if format_code in _PRIMITIVE_DECODERS:
        cls, fmt_char, elem_size = _PRIMITIVE_DECODERS[format_code]
        values = _decode_primitive_vector(body, body_length, fmt_char, elem_size)
        return cls(value=values), consumed
    # Unknown format code — preserve as raw so the rest of the message parses.
    return SecsItemRaw(format_code=format_code, raw_body=body), consumed


# ---------------------------------------------------------------------------
# Helpers for callers building messages by hand
# ---------------------------------------------------------------------------


def _to_list(value: Union[int, float, List]) -> List:
    """Coerce a scalar to a single-element list. SECS primitives are
    multi-element by spec; we tolerate scalars at the public API."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def u1(value: Union[int, List[int]]) -> SecsItemU1:
    return SecsItemU1(value=_to_list(value))


def u2(value: Union[int, List[int]]) -> SecsItemU2:
    return SecsItemU2(value=_to_list(value))


def u4(value: Union[int, List[int]]) -> SecsItemU4:
    return SecsItemU4(value=_to_list(value))


def u8(value: Union[int, List[int]]) -> SecsItemU8:
    return SecsItemU8(value=_to_list(value))


def i1(value: Union[int, List[int]]) -> SecsItemI1:
    return SecsItemI1(value=_to_list(value))


def i2(value: Union[int, List[int]]) -> SecsItemI2:
    return SecsItemI2(value=_to_list(value))


def i4(value: Union[int, List[int]]) -> SecsItemI4:
    return SecsItemI4(value=_to_list(value))


def i8(value: Union[int, List[int]]) -> SecsItemI8:
    return SecsItemI8(value=_to_list(value))


def f4(value: Union[float, List[float]]) -> SecsItemF4:
    return SecsItemF4(value=_to_list(value))


def f8(value: Union[float, List[float]]) -> SecsItemF8:
    return SecsItemF8(value=_to_list(value))


def ascii_(value: str) -> SecsItemAscii:
    """`ascii` is a builtin, so the convenience function gets a trailing _."""
    return SecsItemAscii(value=value)


def binary(value: bytes) -> SecsItemBinary:
    return SecsItemBinary(value=value)


def boolean(value: Union[bool, List[bool]]) -> SecsItemBoolean:
    if isinstance(value, bool):
        return SecsItemBoolean(value=[value])
    return SecsItemBoolean(value=list(value))


def list_(items: List[SecsItem]) -> SecsItemList:
    """`list` is a builtin, so the convenience function gets a trailing _."""
    return SecsItemList(items=items)

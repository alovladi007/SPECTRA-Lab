"""Minimal STDF V4 writer — for round-trip testing.

The parser is the production-relevant artifact; this writer exists
so the parser can be tested against bytes the parser itself didn't
synthesize. The pattern:

  write_records([FAR(...), MIR(...), PIR(...), PTR(...), PRR(...)]) →
      bytes that any STDF-conformant reader (including ours) parses
      back into the same record set.

Coverage matches the parser's: FAR, MIR, PIR, PRR, PTR. Other record
types must be supplied as raw bytes via `write_raw_record(rec_typ,
rec_sub, data)`.

What's NOT in this writer
-------------------------
- Compression (some readers expect gzipped .stdf.gz; this writes raw).
- The full MIR field set — only the fields modeled in `records.MIR`
  are emitted. A reader expecting all 30+ MIR fields would see a
  shorter-than-expected MIR (REC_LEN reflects the truncation; spec-
  conformant readers handle that gracefully).
- OPT_FLAG / scaling fields in PTR. The writer emits the basic
  required fields + the limit/units optionals when set on the input
  PTR dataclass.

This is a test fixture, not a production exporter.
"""

from __future__ import annotations

import struct
from io import BytesIO
from typing import Iterable

from .records import (
    FAR,
    MIR,
    PIR,
    PRR,
    PTR,
    UnknownRecord,
)


def _pack_cn(s: str) -> bytes:
    """1-byte length prefix + ASCII chars. Empty string → b'\\x00'."""
    if len(s) > 255:
        raise ValueError(f"Cn string too long ({len(s)} > 255): {s!r}")
    encoded = s.encode("ascii", errors="replace")
    return struct.pack("B", len(encoded)) + encoded


def _pack_bn(b: bytes) -> bytes:
    if len(b) > 255:
        raise ValueError(f"Bn too long ({len(b)} > 255)")
    return struct.pack("B", len(b)) + b


# Endian-prefix-aware writers.


def _wrap(rec_typ: int, rec_sub: int, data: bytes, endian: str = "<") -> bytes:
    """Prepend a 4-byte header to `data`."""
    return struct.pack(endian + "H", len(data)) + bytes([rec_typ, rec_sub]) + data


def _encode_far(far: FAR) -> bytes:
    return bytes([far.cpu_type & 0xFF, far.stdf_ver & 0xFF])


def _encode_mir(mir: MIR, endian: str = "<") -> bytes:
    e = endian
    return (
        struct.pack(e + "I", mir.setup_t)
        + struct.pack(e + "I", mir.start_t)
        + struct.pack("B", mir.stat_num)
        + mir.mode_cod[:1].encode("ascii", errors="replace")
        + mir.rtst_cod[:1].encode("ascii", errors="replace")
        + mir.prot_cod[:1].encode("ascii", errors="replace")
        + struct.pack(e + "H", mir.burn_tim if mir.burn_tim is not None else 0xFFFF)
        + mir.cmod_cod[:1].encode("ascii", errors="replace")
        + _pack_cn(mir.lot_id)
        + _pack_cn(mir.part_typ)
        + _pack_cn(mir.node_nam)
        + _pack_cn(mir.tstr_typ)
        + _pack_cn(mir.job_nam)
        + _pack_cn(mir.job_rev)
        + _pack_cn(mir.sblot_id)
        + _pack_cn(mir.oper_nam)
        + _pack_cn(mir.exec_typ)
        + _pack_cn(mir.exec_ver)
    )


def _encode_pir(pir: PIR) -> bytes:
    return bytes([pir.head_num & 0xFF, pir.site_num & 0xFF])


def _encode_prr(prr: PRR, endian: str = "<") -> bytes:
    e = endian
    return (
        bytes([prr.head_num & 0xFF, prr.site_num & 0xFF, prr.part_flg & 0xFF])
        + struct.pack(e + "H", prr.num_test)
        + struct.pack(e + "H", prr.hard_bin)
        + struct.pack(e + "H", prr.soft_bin if prr.soft_bin is not None else 0xFFFF)
        + struct.pack(e + "h", prr.x_coord if prr.x_coord is not None else -32768)
        + struct.pack(e + "h", prr.y_coord if prr.y_coord is not None else -32768)
        + struct.pack(e + "I", prr.test_t if prr.test_t is not None else 0xFFFFFFFF)
        + _pack_cn(prr.part_id)
        + _pack_cn(prr.part_txt)
        + _pack_bn(prr.part_fix)
    )


def _encode_ptr(ptr: PTR, endian: str = "<") -> bytes:
    """Encode a PTR with optional limit/units fields when set.

    OPT_FLAG bits:
      0x10 = LO_LIMIT invalid (omit / set bit)
      0x20 = HI_LIMIT invalid (omit / set bit)
    We set the bit *only* when the corresponding limit is None on
    the input; otherwise the bit is clear and the limit is emitted.
    """
    e = endian
    opt_flag = 0
    if ptr.lo_limit is None:
        opt_flag |= 0x10
    if ptr.hi_limit is None:
        opt_flag |= 0x20

    result = ptr.result if ptr.result is not None else 0.0

    body = (
        struct.pack(e + "I", ptr.test_num)
        + bytes([ptr.head_num & 0xFF, ptr.site_num & 0xFF])
        + bytes([ptr.test_flg & 0xFF, ptr.parm_flg & 0xFF])
        + struct.pack(e + "f", result)
        + _pack_cn(ptr.test_txt)
        + _pack_cn(ptr.alarm_id)
        # Trailing optionals — always emit so the parser exercises the
        # full optional-fields code path.
        + struct.pack("B", opt_flag)
        + struct.pack("b", 0)  # RES_SCAL
        + struct.pack("b", 0)  # LLM_SCAL
        + struct.pack("b", 0)  # HLM_SCAL
    )
    if ptr.lo_limit is not None:
        body += struct.pack(e + "f", ptr.lo_limit)
    if ptr.hi_limit is not None:
        body += struct.pack(e + "f", ptr.hi_limit)
    body += _pack_cn(ptr.units or "")
    return body


def write_records(records: Iterable, endian: str = "<") -> bytes:
    """Serialize an iterable of record dataclasses into STDF bytes.

    The first record MUST be a FAR — that's what makes the bytes a
    valid STDF file. The endian prefix passed here must match the
    CPU_TYPE encoded in the FAR (we don't cross-check).

    Returns the complete byte string. Callers typically write this
    to a file or pass it into `parse_records()` for round-trip tests.
    """
    out = BytesIO()
    saw_far = False
    for rec in records:
        if isinstance(rec, FAR):
            data = _encode_far(rec)
            out.write(_wrap(0, 10, data, endian))
            saw_far = True
        elif isinstance(rec, MIR):
            data = _encode_mir(rec, endian)
            out.write(_wrap(1, 10, data, endian))
        elif isinstance(rec, PIR):
            data = _encode_pir(rec)
            out.write(_wrap(5, 10, data, endian))
        elif isinstance(rec, PRR):
            data = _encode_prr(rec, endian)
            out.write(_wrap(5, 20, data, endian))
        elif isinstance(rec, PTR):
            data = _encode_ptr(rec, endian)
            out.write(_wrap(15, 10, data, endian))
        elif isinstance(rec, UnknownRecord):
            out.write(_wrap(rec.rec_typ, rec.rec_sub, rec.data, endian))
        else:
            raise TypeError(f"unsupported record type: {type(rec).__name__}")
    if not saw_far:
        raise ValueError("first record must be FAR")
    return out.getvalue()

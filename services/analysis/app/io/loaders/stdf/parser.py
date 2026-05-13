"""STDF V4 binary parser.

Reads an STDF file (or any IO bytes-like source) and yields parsed
records. Handles:

  - Byte-order auto-detection from the FAR record (CPU_TYPE byte).
  - Length-prefixed records — REC_LEN tells us exactly how many
    bytes follow the 4-byte header.
  - Variable-length strings (Cn — length byte + chars).
  - Variable-length binary (Bn — length byte + bytes).
  - Optional trailing fields on records like PTR (consumed only if
    REC_LEN budget remains).
  - Missing-data sentinels translated to Python None.
  - Unknown record types preserved as `UnknownRecord(data=bytes)` so
    files with mixed record sets still load.

What's NOT in this parser
-------------------------
- Fields the platform doesn't read yet (most of MIR's 30+ trailing
  fields, MPR/FTR record types, the long tail of summary records).
- BCD-encoded datetimes (the spec defines them but the records the
  platform reads use epoch-seconds U4).
- ATR audit-trail records — these can be safely skipped.

Architecture
------------
`STDFReader` opens a file and exposes a `records()` generator. Each
yielded item is a frozen dataclass from `records.py`. Closing the
underlying file is handled by `STDFReader.__enter__` / `__exit__` so
the typical use is:

    with STDFReader(path) as reader:
        for rec in reader.records():
            ...

For ad-hoc parsing of in-memory bytes, use `parse_records(bytes_obj)`
which is the same generator over a `BytesIO`.
"""

from __future__ import annotations

import struct
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Generator, Optional, Union

from .records import (
    FAR,
    MIR,
    PIR,
    PRR,
    PTR,
    RecordHeader,
    UnknownRecord,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# CPU_TYPE values from the STDF V4 spec, FAR record.
CPU_SUN_BE = 0x01  # Sun workstation, big-endian
CPU_PC_LE = 0x02  # Intel / PC, little-endian
CPU_APOLLO = 0x03  # Apollo (deprecated, treated as big-endian)

# Missing-data sentinels per the spec ("Missing/Invalid Data Flags" section).
_SENTINEL_U1 = 0xFF
_SENTINEL_U2 = 0xFFFF
_SENTINEL_U4 = 0xFFFFFFFF
_SENTINEL_I1 = -128  # 0x80 reinterpreted as signed
_SENTINEL_I2 = -32768  # 0x8000
_SENTINEL_I4 = -2147483648  # 0x80000000
# R4 / R8 missing → spec uses any of several values; we treat ±infinity
# and NaN as missing.


class STDFParseError(Exception):
    """Raised when the STDF byte stream is malformed in a way the parser
    can't recover from (e.g. record claims more bytes than the file has
    remaining, FAR is missing or invalid)."""


# ---------------------------------------------------------------------------
# Primitive readers — endianness-aware
# ---------------------------------------------------------------------------


class _ByteReader:
    """Cursor over a bytes buffer with endianness-aware primitive reads.

    All STDF primitives are little-endian on x86-emitted files
    (CPU_TYPE=2) and big-endian on Sun-emitted files (CPU_TYPE=1).
    The reader's `endian_prefix` is set after the FAR is parsed and
    used by all subsequent `_read_*` calls.
    """

    def __init__(self, buf: bytes, endian: str = "<") -> None:
        self._buf = buf
        self._pos = 0
        self.endian = endian  # "<" little, ">" big — struct prefix

    def remaining(self) -> int:
        return len(self._buf) - self._pos

    def read_raw(self, n: int) -> bytes:
        if n < 0 or self._pos + n > len(self._buf):
            raise STDFParseError(
                f"read past end of record (wanted {n} at pos {self._pos}, "
                f"have {len(self._buf)} bytes)"
            )
        out = self._buf[self._pos : self._pos + n]
        self._pos += n
        return out

    def _unpack(self, fmt: str) -> int | float:
        size = struct.calcsize(self.endian + fmt)
        return struct.unpack(self.endian + fmt, self.read_raw(size))[0]

    def u1(self) -> int:
        return self._unpack("B")

    def u2(self) -> int:
        return self._unpack("H")

    def u4(self) -> int:
        return self._unpack("I")

    def i1(self) -> int:
        return self._unpack("b")

    def i2(self) -> int:
        return self._unpack("h")

    def i4(self) -> int:
        return self._unpack("i")

    def r4(self) -> float:
        return self._unpack("f")

    def c1(self) -> str:
        """Single ASCII char; spec uses 0x20 (space) for missing."""
        return self.read_raw(1).decode("ascii", errors="replace")

    def cn(self) -> str:
        """Variable-length ASCII string: 1-byte length prefix, then chars.
        Length of 0 means empty string (not missing)."""
        n = self.u1()
        if n == 0:
            return ""
        return self.read_raw(n).decode("ascii", errors="replace")

    def bn(self) -> bytes:
        """Variable-length binary: 1-byte length prefix, then bytes."""
        n = self.u1()
        if n == 0:
            return b""
        return self.read_raw(n)


# ---------------------------------------------------------------------------
# Missing-data helpers
# ---------------------------------------------------------------------------


def _u4_to_optional(value: int) -> Optional[int]:
    return None if value == _SENTINEL_U4 else value


def _u2_to_optional(value: int) -> Optional[int]:
    return None if value == _SENTINEL_U2 else value


def _i2_to_optional(value: int) -> Optional[int]:
    return None if value == _SENTINEL_I2 else value


def _r4_to_optional(value: float) -> Optional[float]:
    # STDF's missing-data sentinel for R4 isn't a single value — the
    # spec uses bits in the parametric flag bytes (parm_flg / test_flg)
    # to mark invalid. We translate ±inf and NaN to None as a
    # defensive layer; valid measurements never produce those.
    if value != value:  # NaN
        return None
    if value in (float("inf"), float("-inf")):
        return None
    return value


# ---------------------------------------------------------------------------
# Record-specific decoders
# ---------------------------------------------------------------------------


def _decode_far(data: bytes) -> FAR:
    """FAR has fixed length (2 bytes): CPU_TYPE U1, STDF_VER U1.

    FAR is always read in big-endian first (the spec mandates the
    first byte is CPU_TYPE which itself tells us the order). The two
    fields are both single bytes, so endianness doesn't actually
    matter for the read — but downstream records use whatever
    CPU_TYPE indicates."""
    if len(data) < 2:
        raise STDFParseError(f"FAR data too short: {len(data)} bytes")
    cpu_type = data[0]
    stdf_ver = data[1]
    return FAR(cpu_type=cpu_type, stdf_ver=stdf_ver)


def _decode_mir(reader: _ByteReader) -> MIR:
    """Decode the load-bearing subset of MIR. Trailing optional fields
    we don't model are consumed-and-dropped via `remaining()`."""
    setup_t = reader.u4()
    start_t = reader.u4()
    stat_num = reader.u1()
    mode_cod = reader.c1()
    rtst_cod = reader.c1()
    prot_cod = reader.c1()
    burn_tim = _u2_to_optional(reader.u2())
    cmod_cod = reader.c1()
    lot_id = reader.cn()
    part_typ = reader.cn()
    node_nam = reader.cn()
    tstr_typ = reader.cn()
    job_nam = reader.cn()
    job_rev = reader.cn()
    sblot_id = reader.cn()
    oper_nam = reader.cn()
    exec_typ = reader.cn()
    exec_ver = reader.cn()
    # Discard remaining bytes — spec allows additional trailing fields
    # we don't yet need (test_cod, tst_temp, user_txt, ..., supr_nam).
    return MIR(
        setup_t=setup_t,
        start_t=start_t,
        stat_num=stat_num,
        mode_cod=mode_cod,
        rtst_cod=rtst_cod,
        prot_cod=prot_cod,
        burn_tim=burn_tim,
        cmod_cod=cmod_cod,
        lot_id=lot_id,
        part_typ=part_typ,
        node_nam=node_nam,
        tstr_typ=tstr_typ,
        job_nam=job_nam,
        job_rev=job_rev,
        sblot_id=sblot_id,
        oper_nam=oper_nam,
        exec_typ=exec_typ,
        exec_ver=exec_ver,
    )


def _decode_pir(reader: _ByteReader) -> PIR:
    head_num = reader.u1()
    site_num = reader.u1()
    return PIR(head_num=head_num, site_num=site_num)


def _decode_prr(reader: _ByteReader) -> PRR:
    head_num = reader.u1()
    site_num = reader.u1()
    part_flg = reader.u1()
    num_test = reader.u2()
    hard_bin = reader.u2()
    soft_bin = _u2_to_optional(reader.u2()) if reader.remaining() >= 2 else None
    x_coord = _i2_to_optional(reader.i2()) if reader.remaining() >= 2 else None
    y_coord = _i2_to_optional(reader.i2()) if reader.remaining() >= 2 else None
    test_t = _u4_to_optional(reader.u4()) if reader.remaining() >= 4 else None
    part_id = reader.cn() if reader.remaining() >= 1 else ""
    part_txt = reader.cn() if reader.remaining() >= 1 else ""
    part_fix = reader.bn() if reader.remaining() >= 1 else b""
    return PRR(
        head_num=head_num,
        site_num=site_num,
        part_flg=part_flg,
        num_test=num_test,
        hard_bin=hard_bin,
        soft_bin=soft_bin,
        x_coord=x_coord,
        y_coord=y_coord,
        test_t=test_t,
        part_id=part_id,
        part_txt=part_txt,
        part_fix=part_fix,
    )


def _decode_ptr(reader: _ByteReader) -> PTR:
    """PTR has many optional trailing fields. Read mandatory fields
    first, then opportunistically consume optionals based on remaining
    bytes. The OPT_FLAG byte controls whether limits are present in
    the *full* spec but in real-world files the simpler "consume if
    bytes remain" approach works for the records this platform reads."""
    test_num = reader.u4()
    head_num = reader.u1()
    site_num = reader.u1()
    test_flg = reader.u1()
    parm_flg = reader.u1()

    # The R4 result — missing iff test_flg bit 6 set (invalid).
    if test_flg & 0x40:
        # Result is invalid per the flag; consume the 4 bytes and
        # surface as None to consumers.
        _ = reader.r4()
        result: Optional[float] = None
    else:
        result = _r4_to_optional(reader.r4())

    # Optional trailing fields. Each Cn is a 1-byte length prefix; if
    # the prefix is 0 the string is empty. If no bytes remain, default
    # to empty / None.
    test_txt = reader.cn() if reader.remaining() >= 1 else ""
    alarm_id = reader.cn() if reader.remaining() >= 1 else ""

    units: Optional[str] = None
    lo_limit: Optional[float] = None
    hi_limit: Optional[float] = None

    # OPT_FLAG controls which of the remaining fields are present.
    # The full set defined by spec is RES_SCAL, LLM_SCAL, HLM_SCAL,
    # LO_LIMIT, HI_LIMIT, UNITS, C_RESFMT, C_LLMFMT, C_HLMFMT, LO_SPEC,
    # HI_SPEC. We model the user-visible three (units + limits) which
    # are sufficient for parametric distribution display + pass/fail
    # judging.
    if reader.remaining() >= 1:
        opt_flag = reader.u1()
        # Skip RES_SCAL / LLM_SCAL / HLM_SCAL (each 1 byte signed) if
        # bytes remain.
        if reader.remaining() >= 3:
            _ = reader.i1()
            _ = reader.i1()
            _ = reader.i1()
        # LO_LIMIT (R4) — present unless opt_flag bit 4 (0x10) set
        if (opt_flag & 0x10) == 0 and reader.remaining() >= 4:
            lo_limit = _r4_to_optional(reader.r4())
        # HI_LIMIT (R4) — present unless opt_flag bit 5 (0x20) set
        if (opt_flag & 0x20) == 0 and reader.remaining() >= 4:
            hi_limit = _r4_to_optional(reader.r4())
        # UNITS (Cn)
        if reader.remaining() >= 1:
            units = reader.cn()

    return PTR(
        test_num=test_num,
        head_num=head_num,
        site_num=site_num,
        test_flg=test_flg,
        parm_flg=parm_flg,
        result=result,
        test_txt=test_txt,
        alarm_id=alarm_id,
        units=units,
        lo_limit=lo_limit,
        hi_limit=hi_limit,
    )


# Dispatch table: (rec_typ, rec_sub) → decoder
_DECODERS = {
    (1, 10): _decode_mir,
    (5, 10): _decode_pir,
    (5, 20): _decode_prr,
    (15, 10): _decode_ptr,
}


# ---------------------------------------------------------------------------
# Header reader — endianness-aware
# ---------------------------------------------------------------------------


def _read_header(stream: BinaryIO, endian: str) -> Optional[RecordHeader]:
    """Read the next 4-byte header from `stream`. Returns None on EOF
    (clean end of file). Raises STDFParseError on partial / truncated
    header (which indicates corruption, not EOF)."""
    raw = stream.read(4)
    if len(raw) == 0:
        return None
    if len(raw) < 4:
        raise STDFParseError(f"truncated record header: {len(raw)}/4 bytes")
    rec_len = struct.unpack(endian + "H", raw[:2])[0]
    rec_typ = raw[2]
    rec_sub = raw[3]
    return RecordHeader(rec_len=rec_len, rec_typ=rec_typ, rec_sub=rec_sub)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _endian_from_cpu_type(cpu_type: int) -> str:
    """Translate the FAR's CPU_TYPE byte to a `struct` endian prefix."""
    if cpu_type == CPU_PC_LE:
        return "<"
    if cpu_type in (CPU_SUN_BE, CPU_APOLLO):
        return ">"
    # Unknown / future — default to little-endian (most modern files).
    return "<"


def parse_records(source: bytes) -> Generator:
    """Yield STDF records from an in-memory bytes object.

    The first record must be FAR; we read it byte-by-byte to discover
    CPU_TYPE, then use the implied endianness for subsequent records.
    """
    stream = BytesIO(source)
    yield from _parse_from_stream(stream)


def _parse_from_stream(stream: BinaryIO):
    # FAR's REC_LEN is a U2 but the byte order isn't known yet.
    # Per the STDF spec, the FAR is always emitted with the bytes
    # in the order the CPU_TYPE byte specifies — but since FAR's
    # data is only 2 bytes, we can read it as bytes and infer.
    #
    # Strategy: read 4-byte header in little-endian. If REC_LEN is
    # implausible (>1024 — FAR is always exactly 2 bytes of data),
    # try big-endian. The header byte order matches the file's
    # CPU_TYPE byte order, so we use whichever yields rec_len=2.
    raw_header = stream.read(4)
    if len(raw_header) < 4:
        raise STDFParseError(f"file too short for FAR header: {len(raw_header)}/4")

    # Try little-endian first.
    rec_len_le = struct.unpack("<H", raw_header[:2])[0]
    rec_len_be = struct.unpack(">H", raw_header[:2])[0]
    rec_typ = raw_header[2]
    rec_sub = raw_header[3]

    if (rec_typ, rec_sub) != (0, 10):
        raise STDFParseError(f"first record is not FAR (got {rec_typ},{rec_sub})")

    # FAR's data is exactly 2 bytes (CPU_TYPE + STDF_VER). The endian
    # that yields rec_len=2 is the file's byte order.
    if rec_len_le == 2:
        endian = "<"
        rec_len = 2
    elif rec_len_be == 2:
        endian = ">"
        rec_len = 2
    else:
        raise STDFParseError(
            f"FAR rec_len neither 2 (LE) nor 2 (BE); got LE={rec_len_le}, "
            f"BE={rec_len_be} — file may be corrupt or non-STDF"
        )

    far_data = stream.read(rec_len)
    if len(far_data) < rec_len:
        raise STDFParseError(f"truncated FAR data: {len(far_data)}/{rec_len}")
    far = _decode_far(far_data)

    # Now switch to the byte order the CPU_TYPE byte specifies and
    # validate it matches what we just inferred (sanity check —
    # disagreement would be a corrupt or weird file).
    inferred_endian = _endian_from_cpu_type(far.cpu_type)
    if inferred_endian != endian:
        # Trust the CPU_TYPE — that's the spec's authoritative source.
        endian = inferred_endian

    yield far

    # Stream the rest.
    while True:
        header = _read_header(stream, endian)
        if header is None:
            return  # clean EOF
        data = stream.read(header.rec_len)
        if len(data) < header.rec_len:
            raise STDFParseError(
                f"truncated record ({header.rec_typ},{header.rec_sub}): "
                f"{len(data)}/{header.rec_len} bytes"
            )
        decoder = _DECODERS.get(header.kind)
        if decoder is None:
            yield UnknownRecord(
                rec_typ=header.rec_typ,
                rec_sub=header.rec_sub,
                data=data,
            )
            continue
        reader = _ByteReader(data, endian=endian)
        yield decoder(reader)


class STDFReader:
    """Open an STDF file and stream records.

    Usage:
        with STDFReader(path) as reader:
            for rec in reader.records():
                ...

    Construction with a `Path` opens the underlying file lazily on the
    first `records()` call; the context manager closes it. For
    in-memory bytes use `parse_records(bytes_obj)` directly.
    """

    def __init__(self, path: Union[Path, str]) -> None:
        self._path = Path(path)
        self._fh: Optional[BinaryIO] = None

    def __enter__(self) -> "STDFReader":
        self._fh = self._path.open("rb")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def records(self) -> Generator:
        """Yield records. Must be called inside the `with` block."""
        if self._fh is None:
            raise RuntimeError("STDFReader must be used as a context manager")
        yield from _parse_from_stream(self._fh)

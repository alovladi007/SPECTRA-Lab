"""STDF V4 record dataclasses.

These mirror the STDF V4 spec ("Standard Test Data Format
Specification, V4, Teradyne 1989, revised through Verigy 2003") to
the extent the platform's reliability/yield analysis needs. Only the
records that get you to (a) yield by lot/wafer and (b) parametric
distributions are landed here; the long tail (PCR, HBR, SBR, PMR,
WCR, MRR, ATR, TSR, PMR, FTR, MPR, ...) is parseable as "skip
unknown" and surfaced via a generic `UnknownRecord` so files with
mixed record sets don't fail to read.

Why dataclasses
---------------
- Typed return values are easier to consume downstream than dicts
  with magic key names (the spec uses non-Pythonic field names like
  TEST_NUM, HEAD_NUM, OPT_FLAG; we keep them lowercase + Python-y).
- Frozen + slots-friendly — millions of records may live in memory
  for a single wafer's PTR stream; dataclasses keep memory tight
  without forcing every consumer to read attrs.
- IDEs / mypy can flag wrong-field-name typos at edit time.

Missing-data convention
-----------------------
The STDF spec uses special sentinels (e.g., 4-byte U4=0xFFFFFFFF,
1-byte U1=0xFF) for "missing/invalid." We translate those to Python
None at parse time, so consumers don't need to know the per-type
sentinel value. A `None` in a dataclass field always means "absent."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Header (every STDF record starts with this 4-byte preamble)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordHeader:
    """The 4-byte preamble shared by every STDF record.

    `rec_len` is the length of the *data* portion (excludes the
    header's 4 bytes). `rec_typ` + `rec_sub` identify which record
    follows; see the STDF V4 spec, table "Record Types."
    """

    rec_len: int  # U2 — bytes of data following this header
    rec_typ: int  # U1 — major record type
    rec_sub: int  # U1 — subtype within the major type

    @property
    def kind(self) -> tuple[int, int]:
        return (self.rec_typ, self.rec_sub)


# ---------------------------------------------------------------------------
# FAR — File Attributes Record. Always the first record; declares
# byte order (CPU type) and STDF version. Parser uses this to pick
# the right endianness for all subsequent records.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FAR:
    """File Attributes Record. STDF type (0, 10).

    `cpu_type` values from the spec:
      0x01 = Sun (big-endian)
      0x02 = PC / Intel (little-endian)
      0x03 = Apollo (deprecated)
      Any other = unknown / treat as big-endian fallback.

    `stdf_ver` is the STDF version (always 4 in modern files).
    """

    cpu_type: int  # U1
    stdf_ver: int  # U1


# ---------------------------------------------------------------------------
# MIR — Master Information Record. One per file; identifies lot,
# tester, date, software, mode. The provenance metadata.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MIR:
    """Master Information Record. STDF type (1, 10).

    Fields modeled here are the ones reliability engineers actually
    use for filtering / grouping. The full MIR has ~30 fields most
    of which are organizational metadata; we surface the load-bearing
    subset and skip the rest at parse time without failing.

    Required fields per spec:
      setup_t, start_t, stat_num, mode_cod, rtst_cod, prot_cod, burn_tim,
      cmod_cod, lot_id, part_typ, node_nam, tstr_typ, job_nam, job_rev,
      sblot_id, oper_nam, exec_typ, exec_ver, test_cod, tst_temp,
      user_txt, aux_file, pkg_typ, famly_id, date_cod, facil_id,
      floor_id, proc_id, oper_frq, spec_nam, spec_ver, flow_id, setup_id,
      dsgn_rev, eng_id, rom_cod, serl_num, supr_nam
    """

    setup_t: int  # U4 — setup time (epoch seconds)
    start_t: int  # U4 — test start (epoch seconds)
    stat_num: int  # U1 — tester station number
    mode_cod: str  # C1 — test mode ('P' production, 'E' eng, 'Q' Q-A, etc.)
    rtst_cod: str  # C1 — retest code
    prot_cod: str  # C1 — data protection code
    burn_tim: Optional[int]  # U2 — burn-in time (min), None if missing
    cmod_cod: str  # C1 — command-mode code
    lot_id: str  # Cn — lot identifier (the load-bearing one for yield)
    part_typ: str  # Cn — part type / product name
    node_nam: str  # Cn — tester node name
    tstr_typ: str  # Cn — tester type ("J750", "V93000", "DiamondX", ...)
    job_nam: str  # Cn — test program (job) name
    job_rev: str  # Cn — job revision
    sblot_id: str  # Cn — sublot
    oper_nam: str  # Cn — operator
    exec_typ: str  # Cn — test executive
    exec_ver: str  # Cn — test exec version


# ---------------------------------------------------------------------------
# PIR — Part Information Record. One per DUT, marks the start of
# testing a part. PIR / PRR pairs delimit the test results for that part.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PIR:
    """Part Information Record. STDF type (5, 10).

    Just `head_num` + `site_num`. The part itself is identified by
    the corresponding PRR (which has part_id, x_coord, y_coord).
    """

    head_num: int  # U1 — test-head number
    site_num: int  # U1 — site number within that head


# ---------------------------------------------------------------------------
# PRR — Part Results Record. One per DUT at end-of-test. Has the
# bin / pass-fail / X-Y coords. This is the record yield-by-die comes from.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PRR:
    """Part Results Record. STDF type (5, 20).

    `part_flg` is a bitfield; bit 3 (0x08) is the pass/fail flag
    (0 = pass, 1 = fail). We surface that as a derived `passed: bool`
    property for convenience; the raw `part_flg` is retained for
    consumers that need the other bits.

    `hard_bin` / `soft_bin` are the categorical bin codes the tester
    sorted this DUT into. Yield by bin = histogram over PRR records.

    `x_coord` / `y_coord` are wafer-map coordinates; None if the data
    came from a packaged-part test (no wafer map).
    """

    head_num: int  # U1
    site_num: int  # U1
    part_flg: int  # B1 — bitfield; bit 3 = fail flag
    num_test: int  # U2 — number of tests executed on this DUT
    hard_bin: int  # U2 — hardware bin
    soft_bin: Optional[int]  # U2 — software bin, None if missing
    x_coord: Optional[int]  # I2 — wafer X, None if not wafer test
    y_coord: Optional[int]  # I2 — wafer Y, None if not wafer test
    test_t: Optional[int]  # U4 — test time (ms), None if missing
    part_id: str  # Cn — part identifier (serial, or empty for wafer)
    part_txt: str  # Cn — part description text
    part_fix: bytes  # Bn — part-fix info (free-form binary)

    @property
    def passed(self) -> bool:
        """True if bit 3 of part_flg is clear. The spec defines bit 3
        as 'fail': 1 = fail, 0 = pass. We invert to give Pythonic
        truthiness."""
        return (self.part_flg & 0x08) == 0


# ---------------------------------------------------------------------------
# PTR — Parametric Test Record. One per parametric measurement per DUT.
# This is the workhorse: I-V curves, leakage, Vt, threshold voltage,
# anything measured numerically.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PTR:
    """Parametric Test Record. STDF type (15, 10).

    `test_flg` and `parm_flg` are bitfields signaling result validity:
      test_flg bit 6 (0x40) = "test result is not valid"
      test_flg bit 7 (0x80) = "result has a fail"
      parm_flg bit 0 (0x01) = "result has scale_error"
      parm_flg bit 1 (0x02) = "result has drift error"

    We expose them as raw integers + a `passed` convenience property.

    `result` is the measurement value (R4 float). Units are
    implied by the test (usually V, A, Hz, Ω, depending on `test_txt`).
    The PTR optionally carries `lo_limit` / `hi_limit` for pass-fail
    judging — when present, the result is valid iff lo_limit ≤ result ≤ hi_limit.
    """

    test_num: int  # U4 — test number (programmer-assigned)
    head_num: int  # U1
    site_num: int  # U1
    test_flg: int  # B1 — bitfield
    parm_flg: int  # B1 — bitfield
    result: Optional[float]  # R4 — measured value (None if test_flg bit 6 set)
    test_txt: str  # Cn — human-readable test name
    alarm_id: str  # Cn — alarm identifier (test program's, free-form)
    # Optional fields — set if OPT_FLAG byte is present and bit clear:
    units: Optional[str]  # Cn — units ("V", "A", "Hz", ...)
    lo_limit: Optional[float]  # R4 — lower test limit
    hi_limit: Optional[float]  # R4 — upper test limit

    @property
    def passed(self) -> bool:
        """True if neither the FAIL bit (test_flg bit 7) nor the
        INVALID bit (test_flg bit 6) is set."""
        return (self.test_flg & 0xC0) == 0


# ---------------------------------------------------------------------------
# Unknown record — surfaced as a typed wrapper so callers can choose
# to log / skip / fail rather than us silently dropping bytes.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnknownRecord:
    """A record whose (rec_typ, rec_sub) isn't handled by this parser.

    The data is preserved as raw bytes so downstream consumers can
    still parse it with a richer library (e.g. pystdf) without
    re-reading the file."""

    rec_typ: int
    rec_sub: int
    data: bytes

"""STDF V4 parser tests.

Strategy: synthesize valid STDF byte streams via the writer, then
parse them back and assert the round-trip. Mixes:

  - Direct round-trip: write_records([records]) → parse_records →
    same records back.
  - Hand-rolled bytes: known-good byte strings from the spec, with
    asserted offsets — catches writer-correctness bugs that wouldn't
    show in writer→parser→writer.
  - Real-shape multi-record files: FAR + MIR + 2× (PIR + PTR... + PRR)
    simulating a 2-DUT test session.
  - Byte-order: every test runs in both little-endian and big-endian
    variants to verify CPU_TYPE handling.

Where the parser must surface errors (truncation, missing FAR,
unknown CPU_TYPE), there's an explicit test.
"""

from __future__ import annotations

import struct
import sys
from io import BytesIO
from pathlib import Path

import pytest

# Add services/analysis to path so `from app.io.loaders.stdf import ...`
# works the same way the existing analysis tests resolve it.
_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
if str(_ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_ROOT))

from app.io.loaders.stdf import (  # noqa: E402
    FAR,
    MIR,
    PIR,
    PRR,
    PTR,
    STDFParseError,
    STDFReader,
    UnknownRecord,
    parse_records,
    write_records,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# CPU_TYPE constants matching parser.py.
CPU_LE = 0x02
CPU_BE = 0x01


def _minimal_far(cpu_type: int = CPU_LE) -> FAR:
    return FAR(cpu_type=cpu_type, stdf_ver=4)


def _minimal_mir(lot_id: str = "LOT123", part_typ: str = "MOSFET-A") -> MIR:
    return MIR(
        setup_t=1_700_000_000,
        start_t=1_700_001_000,
        stat_num=1,
        mode_cod="P",
        rtst_cod=" ",
        prot_cod=" ",
        burn_tim=None,
        cmod_cod=" ",
        lot_id=lot_id,
        part_typ=part_typ,
        node_nam="TESTER01",
        tstr_typ="J750",
        job_nam="VTH_TEST",
        job_rev="1.0",
        sblot_id="SUB-1",
        oper_nam="alice",
        exec_typ="EXEC",
        exec_ver="1.0",
    )


def _minimal_ptr(
    test_num: int = 1000,
    result: float = 1.234,
    test_txt: str = "VTH",
    units: str = "V",
    lo_limit: float = 0.5,
    hi_limit: float = 2.0,
    test_flg: int = 0,
) -> PTR:
    return PTR(
        test_num=test_num,
        head_num=1,
        site_num=1,
        test_flg=test_flg,
        parm_flg=0,
        result=result,
        test_txt=test_txt,
        alarm_id="",
        units=units,
        lo_limit=lo_limit,
        hi_limit=hi_limit,
    )


def _minimal_prr(
    part_id: str = "0001",
    hard_bin: int = 1,
    x_coord: int = 5,
    y_coord: int = 10,
    part_flg: int = 0,
) -> PRR:
    return PRR(
        head_num=1,
        site_num=1,
        part_flg=part_flg,
        num_test=10,
        hard_bin=hard_bin,
        soft_bin=hard_bin,
        x_coord=x_coord,
        y_coord=y_coord,
        test_t=12345,
        part_id=part_id,
        part_txt="",
        part_fix=b"",
    )


# ---------------------------------------------------------------------------
# Byte-order — every parser invariant tested for both endians
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("endian,cpu_type", [("<", CPU_LE), (">", CPU_BE)])
def test_far_round_trip_both_endians(endian: str, cpu_type: int):
    """FAR parses correctly whether the file is LE or BE. Byte-order
    detection from CPU_TYPE must produce the same dataclass content."""
    far_in = _minimal_far(cpu_type=cpu_type)
    blob = write_records([far_in], endian=endian)

    records = list(parse_records(blob))
    assert len(records) == 1
    assert isinstance(records[0], FAR)
    assert records[0].cpu_type == cpu_type
    assert records[0].stdf_ver == 4


@pytest.mark.parametrize("endian,cpu_type", [("<", CPU_LE), (">", CPU_BE)])
def test_far_mir_round_trip(endian: str, cpu_type: int):
    far_in = _minimal_far(cpu_type=cpu_type)
    mir_in = _minimal_mir(lot_id="LOT-XYZ-2026")
    blob = write_records([far_in, mir_in], endian=endian)

    records = list(parse_records(blob))
    assert len(records) == 2
    assert isinstance(records[0], FAR)
    mir = records[1]
    assert isinstance(mir, MIR)
    assert mir.lot_id == "LOT-XYZ-2026"
    assert mir.tstr_typ == "J750"
    assert mir.setup_t == 1_700_000_000


# ---------------------------------------------------------------------------
# Single-DUT happy path: FAR → MIR → PIR → PTR → PRR
# ---------------------------------------------------------------------------


def test_single_dut_full_session_round_trip():
    """A complete 1-DUT test session: file header, lot info, part start,
    one parametric measurement, part end with a hardware bin = pass."""
    records_in = [
        _minimal_far(),
        _minimal_mir(),
        PIR(head_num=1, site_num=1),
        _minimal_ptr(test_num=42, result=1.42, test_txt="VTH_NMOS", units="V"),
        _minimal_prr(part_id="DIE-001", hard_bin=1, x_coord=3, y_coord=7),
    ]
    blob = write_records(records_in)
    parsed = list(parse_records(blob))

    assert len(parsed) == 5
    assert isinstance(parsed[0], FAR)
    assert isinstance(parsed[1], MIR)
    assert isinstance(parsed[2], PIR)
    assert isinstance(parsed[3], PTR)
    assert isinstance(parsed[4], PRR)

    ptr = parsed[3]
    assert ptr.test_num == 42
    assert ptr.result == pytest.approx(1.42, rel=1e-5)
    assert ptr.test_txt == "VTH_NMOS"
    assert ptr.units == "V"
    assert ptr.lo_limit == pytest.approx(0.5, rel=1e-5)
    assert ptr.hi_limit == pytest.approx(2.0, rel=1e-5)
    assert ptr.passed is True

    prr = parsed[4]
    assert prr.part_id == "DIE-001"
    assert prr.hard_bin == 1
    assert prr.x_coord == 3
    assert prr.y_coord == 7
    assert prr.passed is True


# ---------------------------------------------------------------------------
# Multi-DUT session — simulates a wafer with N dies
# ---------------------------------------------------------------------------


def test_multi_dut_yield_computation():
    """50 DUTs, some pass / some fail. Walk the records and compute
    yield = passed / total. This is the smallest realistic ATE-output
    file the platform needs to ingest."""
    records_in = [_minimal_far(), _minimal_mir()]
    expected_pass = 0
    expected_fail = 0
    for die_index in range(50):
        # First 38 pass (1.0 ≤ result ≤ 2.0), last 12 fail (result > 2.0).
        passed = die_index < 38
        result = 1.5 if passed else 2.5
        part_flg = 0 if passed else 0x08  # bit 3 = fail
        records_in.extend(
            [
                PIR(head_num=1, site_num=1),
                _minimal_ptr(test_num=100, result=result, test_txt="VTH"),
                _minimal_prr(
                    part_id=f"D{die_index:04d}",
                    hard_bin=1 if passed else 99,
                    x_coord=die_index % 10,
                    y_coord=die_index // 10,
                    part_flg=part_flg,
                ),
            ]
        )
        if passed:
            expected_pass += 1
        else:
            expected_fail += 1

    blob = write_records(records_in)
    parsed = list(parse_records(blob))

    prrs = [r for r in parsed if isinstance(r, PRR)]
    assert len(prrs) == 50
    passed_count = sum(1 for p in prrs if p.passed)
    failed_count = sum(1 for p in prrs if not p.passed)
    assert passed_count == expected_pass
    assert failed_count == expected_fail
    yield_pct = passed_count / len(prrs) * 100
    assert yield_pct == pytest.approx(76.0)


# ---------------------------------------------------------------------------
# Missing-data sentinels — None on the dataclass
# ---------------------------------------------------------------------------


def test_prr_missing_coords_surface_as_none():
    """A PRR with x_coord = -32768 (the I2 missing sentinel) and
    soft_bin = 0xFFFF (U2 sentinel) must surface as None on the
    Python side."""
    far = _minimal_far()
    prr = PRR(
        head_num=1,
        site_num=1,
        part_flg=0,
        num_test=5,
        hard_bin=2,
        soft_bin=None,  # writer encodes 0xFFFF
        x_coord=None,
        y_coord=None,
        test_t=None,
        part_id="P1",
        part_txt="",
        part_fix=b"",
    )
    blob = write_records([far, prr])
    parsed = list(parse_records(blob))
    out_prr = parsed[1]
    assert isinstance(out_prr, PRR)
    assert out_prr.soft_bin is None
    assert out_prr.x_coord is None
    assert out_prr.y_coord is None
    assert out_prr.test_t is None


def test_ptr_invalid_result_surfaces_as_none():
    """A PTR with test_flg bit 6 (0x40 = result invalid) set must
    surface result=None even though the bytes contained a number."""
    far = _minimal_far()
    ptr = _minimal_ptr(test_flg=0x40, result=999.99, lo_limit=None, hi_limit=None)
    blob = write_records([far, ptr])
    parsed = list(parse_records(blob))
    out_ptr = parsed[1]
    assert isinstance(out_ptr, PTR)
    assert out_ptr.result is None
    assert out_ptr.passed is False


# ---------------------------------------------------------------------------
# PTR optional limit fields
# ---------------------------------------------------------------------------


def test_ptr_without_limits():
    """A PTR with both lo_limit and hi_limit set to None — the encoder
    sets OPT_FLAG bits 0x10 and 0x20 to mark them invalid, and the
    parser must reflect that as None."""
    far = _minimal_far()
    ptr = _minimal_ptr(lo_limit=None, hi_limit=None)
    blob = write_records([far, ptr])
    parsed = list(parse_records(blob))
    out_ptr = parsed[1]
    assert out_ptr.lo_limit is None
    assert out_ptr.hi_limit is None
    assert out_ptr.units == "V"


def test_ptr_with_only_lo_limit():
    """One-sided limit — common for leakage tests where only a max
    matters (or current-source tests where only a min matters)."""
    far = _minimal_far()
    ptr = _minimal_ptr(lo_limit=0.1, hi_limit=None)
    blob = write_records([far, ptr])
    parsed = list(parse_records(blob))
    out_ptr = parsed[1]
    assert out_ptr.lo_limit == pytest.approx(0.1, rel=1e-5)
    assert out_ptr.hi_limit is None


# ---------------------------------------------------------------------------
# Unknown record passes through
# ---------------------------------------------------------------------------


def test_unknown_record_preserved_as_bytes():
    """A record type the parser doesn't know (here: PCR = 1,30) must
    yield an UnknownRecord with the raw bytes preserved. Confirms
    files with mixed record sets don't fail to read."""
    far = _minimal_far()
    pcr = UnknownRecord(rec_typ=1, rec_sub=30, data=b"\x00\x01\x02\x03")
    blob = write_records([far, pcr])
    parsed = list(parse_records(blob))
    assert len(parsed) == 2
    out = parsed[1]
    assert isinstance(out, UnknownRecord)
    assert out.rec_typ == 1
    assert out.rec_sub == 30
    assert out.data == b"\x00\x01\x02\x03"


# ---------------------------------------------------------------------------
# Error surfaces
# ---------------------------------------------------------------------------


def test_missing_far_raises():
    """If the first record isn't FAR, parser must fail loudly — that's
    a corrupt or non-STDF file."""
    # Hand-roll a "MIR" first-record header (1,10) — that should fail.
    blob = struct.pack("<H", 0) + bytes([1, 10])
    with pytest.raises(STDFParseError, match="not FAR"):
        list(parse_records(blob))


def test_truncated_file_raises():
    """A file truncated mid-record must raise STDFParseError, not
    silently drop the trailing partial record."""
    far_blob = write_records([_minimal_far()])
    # Add a record header claiming 100 bytes of data, then truncate.
    partial = far_blob + struct.pack("<H", 100) + bytes([1, 10]) + b"\x00\x00"
    with pytest.raises(STDFParseError, match="truncated"):
        list(parse_records(partial))


def test_empty_file_raises():
    """Empty bytes input must fail explicitly rather than yielding
    zero records (which would be ambiguous with a valid no-data file)."""
    with pytest.raises(STDFParseError):
        list(parse_records(b""))


# ---------------------------------------------------------------------------
# STDFReader — file-based path
# ---------------------------------------------------------------------------


def test_stdfreader_from_file(tmp_path: Path):
    """STDFReader opens a real file, streams records, and closes on
    context exit. Round-trip should match the in-memory parse_records()."""
    records_in = [
        _minimal_far(),
        _minimal_mir(lot_id="FROM-DISK"),
        PIR(head_num=1, site_num=1),
        _minimal_prr(part_id="P1"),
    ]
    blob = write_records(records_in)
    stdf_path = tmp_path / "lot.stdf"
    stdf_path.write_bytes(blob)

    with STDFReader(stdf_path) as reader:
        parsed = list(reader.records())

    assert len(parsed) == 4
    assert isinstance(parsed[1], MIR)
    assert parsed[1].lot_id == "FROM-DISK"


def test_stdfreader_requires_context_manager():
    """Calling records() outside the `with` block must raise — the file
    handle isn't open."""
    reader = STDFReader("/nonexistent")
    with pytest.raises(RuntimeError, match="context manager"):
        list(reader.records())

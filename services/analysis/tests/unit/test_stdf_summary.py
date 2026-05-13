"""Tests for STDF summary statistics (yield, parametric Cpk, wafer map).

Strategy: synthesize STDF records in-memory (no parser involvement) so
the tests focus on summary logic rather than parser+summary integration.
A handful of round-trip tests through parse_records() verify the
end-to-end flow still works after the parser PR landed.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
if str(_ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_ROOT))

from app.io.loaders.stdf import (  # noqa: E402
    MIR,
    PIR,
    PRR,
    PTR,
    FAR,
    ParametricSummary,
    WaferMap,
    YieldSummary,
    build_wafer_map,
    compute_parametric_summary,
    compute_yield_summary,
    parse_records,
    write_records,
)

# ---------------------------------------------------------------------------
# Helpers — direct record construction, no parser round-trip
# ---------------------------------------------------------------------------


def _mir(lot_id: str = "LOT-1", part_typ: str = "M-A") -> MIR:
    return MIR(
        setup_t=0,
        start_t=0,
        stat_num=1,
        mode_cod="P",
        rtst_cod=" ",
        prot_cod=" ",
        burn_tim=None,
        cmod_cod=" ",
        lot_id=lot_id,
        part_typ=part_typ,
        node_nam="N",
        tstr_typ="J750",
        job_nam="J",
        job_rev="1",
        sblot_id="",
        oper_nam="op",
        exec_typ="",
        exec_ver="",
    )


def _prr(
    *,
    hard_bin: int = 1,
    passed: bool = True,
    x: int = 0,
    y: int = 0,
    part_id: str = "P",
) -> PRR:
    return PRR(
        head_num=1,
        site_num=1,
        part_flg=0 if passed else 0x08,
        num_test=1,
        hard_bin=hard_bin,
        soft_bin=hard_bin,
        x_coord=x,
        y_coord=y,
        test_t=0,
        part_id=part_id,
        part_txt="",
        part_fix=b"",
    )


def _ptr(
    test_num: int,
    result: float,
    *,
    test_txt: str = "T",
    units: str = "V",
    lo: float = 0.0,
    hi: float = 1.0,
    invalid: bool = False,
) -> PTR:
    return PTR(
        test_num=test_num,
        head_num=1,
        site_num=1,
        test_flg=0x40 if invalid else 0,
        parm_flg=0,
        result=None if invalid else result,
        test_txt=test_txt,
        alarm_id="",
        units=units,
        lo_limit=lo,
        hi_limit=hi,
    )


# ---------------------------------------------------------------------------
# Yield summary
# ---------------------------------------------------------------------------


def test_yield_summary_empty_records_returns_zero():
    """Records with no PRRs → all zero counts, 0% yield."""
    summary = compute_yield_summary([])
    assert summary.total_dut == 0
    assert summary.passed == 0
    assert summary.failed == 0
    assert summary.yield_pct == 0.0
    assert summary.bin_counts == {}
    assert summary.lot_id is None


def test_yield_summary_all_pass():
    records = [
        _prr(hard_bin=1, passed=True),
        _prr(hard_bin=1, passed=True),
        _prr(hard_bin=1, passed=True),
    ]
    summary = compute_yield_summary(records)
    assert summary.total_dut == 3
    assert summary.passed == 3
    assert summary.failed == 0
    assert summary.yield_pct == pytest.approx(100.0)
    assert summary.bin_counts == {1: 3}


def test_yield_summary_mixed_pass_fail():
    """76% yield (38 pass / 50 total) — matches the parser test's
    50-DUT scenario."""
    records = []
    for i in range(50):
        passed = i < 38
        records.append(_prr(hard_bin=1 if passed else 99, passed=passed))
    summary = compute_yield_summary(records)
    assert summary.total_dut == 50
    assert summary.passed == 38
    assert summary.failed == 12
    assert summary.yield_pct == pytest.approx(76.0)
    assert summary.bin_counts == {1: 38, 99: 12}


def test_yield_summary_pulls_provenance_from_mir():
    """The first MIR seen sets lot_id / part_typ / tstr_typ — these
    show up on the YieldSummary for downstream grouping."""
    records = [
        _mir(lot_id="LOT-ABC-2026", part_typ="MOSFET-PMOS"),
        _prr(passed=True),
        _prr(passed=False),
    ]
    summary = compute_yield_summary(records)
    assert summary.lot_id == "LOT-ABC-2026"
    assert summary.part_typ == "MOSFET-PMOS"
    assert summary.tstr_typ == "J750"


def test_yield_summary_x_y_range():
    """When PRRs have wafer X/Y coords, the summary reports the extent."""
    records = [
        _prr(x=0, y=0),
        _prr(x=5, y=3),
        _prr(x=2, y=7),
    ]
    summary = compute_yield_summary(records)
    assert summary.x_range == (0, 5)
    assert summary.y_range == (0, 7)


def test_yield_summary_bin_histogram():
    """Bin counts aggregate by hard_bin code regardless of pass/fail.
    Useful for fab dashboards that show 'bin 1: 80%, bin 2: 15%, ...'."""
    records = [
        _prr(hard_bin=1, passed=True),
        _prr(hard_bin=1, passed=True),
        _prr(hard_bin=2, passed=False),
        _prr(hard_bin=2, passed=False),
        _prr(hard_bin=3, passed=False),
    ]
    summary = compute_yield_summary(records)
    assert summary.bin_counts == {1: 2, 2: 2, 3: 1}


# ---------------------------------------------------------------------------
# Parametric summary — Cpk math
# ---------------------------------------------------------------------------


def test_parametric_summary_single_test():
    """One test, three DUTs. Verify count, mean, min, max, percentiles."""
    records = [
        _ptr(1000, 1.0, test_txt="VTH", units="V", lo=0.5, hi=1.5),
        _ptr(1000, 1.1, test_txt="VTH", units="V", lo=0.5, hi=1.5),
        _ptr(1000, 1.2, test_txt="VTH", units="V", lo=0.5, hi=1.5),
    ]
    summary = compute_parametric_summary(records)
    assert 1000 in summary
    ps = summary[1000]
    assert ps.test_txt == "VTH"
    assert ps.units == "V"
    assert ps.count == 3
    assert ps.invalid == 0
    assert ps.mean == pytest.approx(1.1, rel=1e-6)
    assert ps.min == pytest.approx(1.0)
    assert ps.max == pytest.approx(1.2)
    assert ps.lo_limit == pytest.approx(0.5)
    assert ps.hi_limit == pytest.approx(1.5)
    assert ps.out_of_limits == 0


def test_parametric_summary_cpk_centered_process():
    """Centered process with std = 0.1, limits [0.5, 1.5] → mean = 1.0.
    Cpk = min((1.0-0.5)/(3*0.1), (1.5-1.0)/(3*0.1)) = min(1.667, 1.667) = 1.667"""
    # 11 evenly-spaced values from 0.85 to 1.15, mean = 1.0
    # std calculation: equally spaced symmetric → std ≈ 0.0949
    values = [0.85 + i * 0.03 for i in range(11)]
    records = [_ptr(2000, v, lo=0.5, hi=1.5) for v in values]
    summary = compute_parametric_summary(records)
    ps = summary[2000]
    # Centered process → both Cpk sides should be equal.
    assert ps.cpk is not None
    assert ps.cpk > 0  # process inside spec
    # Sanity: with mean=1.0 and the math above, Cpk = 0.5 / (3*std).
    expected_cpk = 0.5 / (3 * ps.std)
    assert ps.cpk == pytest.approx(expected_cpk, rel=1e-3)


def test_parametric_summary_cpk_one_sided_lower_limit():
    """Leakage-style test: only an upper limit matters. lo_limit=None,
    hi_limit=0.001. Cpk computed only on the upper side."""
    values = [0.0001, 0.0002, 0.00015, 0.00018, 0.00012]
    records = [
        PTR(
            test_num=3000,
            head_num=1,
            site_num=1,
            test_flg=0,
            parm_flg=0,
            result=v,
            test_txt="ILK",
            alarm_id="",
            units="A",
            lo_limit=None,
            hi_limit=0.001,
        )
        for v in values
    ]
    summary = compute_parametric_summary(records)
    ps = summary[3000]
    assert ps.lo_limit is None
    assert ps.hi_limit == pytest.approx(0.001)
    assert ps.cpk is not None
    # Expected Cpk = (hi_limit - mean) / (3 * std)
    expected = (0.001 - ps.mean) / (3 * ps.std)
    assert ps.cpk == pytest.approx(expected, rel=1e-3)


def test_parametric_summary_cpk_no_limits_is_none():
    """If neither limit is set, Cpk is undefined → None."""
    records = [
        PTR(
            test_num=4000,
            head_num=1,
            site_num=1,
            test_flg=0,
            parm_flg=0,
            result=v,
            test_txt="X",
            alarm_id="",
            units="",
            lo_limit=None,
            hi_limit=None,
        )
        for v in (1.0, 1.1, 1.2)
    ]
    summary = compute_parametric_summary(records)
    assert summary[4000].cpk is None


def test_parametric_summary_zero_std_returns_inf_cpk():
    """All-identical measurements → std = 0 → Cpk = inf by convention.
    Confirms the divide-by-zero guard."""
    records = [_ptr(5000, 1.0, lo=0.5, hi=1.5) for _ in range(5)]
    summary = compute_parametric_summary(records)
    ps = summary[5000]
    assert ps.std == 0.0
    assert ps.cpk == float("inf")


def test_parametric_summary_invalid_results_excluded_from_stats():
    """PTRs flagged invalid (test_flg bit 6) must be counted separately
    but excluded from mean/std/min/max."""
    records = [
        _ptr(6000, 1.0, lo=0.5, hi=1.5),
        _ptr(6000, 1.1, lo=0.5, hi=1.5),
        _ptr(6000, 0.0, invalid=True),  # invalid; result -> None
        _ptr(6000, 1.2, lo=0.5, hi=1.5),
    ]
    summary = compute_parametric_summary(records)
    ps = summary[6000]
    assert ps.count == 3  # 3 valid
    assert ps.invalid == 1
    assert ps.mean == pytest.approx(1.1, rel=1e-6)
    assert ps.min == pytest.approx(1.0)


def test_parametric_summary_out_of_limits_count():
    """Two of five values are outside the [0.9, 1.1] window."""
    records = [
        _ptr(7000, 0.5, lo=0.9, hi=1.1),  # below
        _ptr(7000, 1.0, lo=0.9, hi=1.1),
        _ptr(7000, 1.05, lo=0.9, hi=1.1),
        _ptr(7000, 1.5, lo=0.9, hi=1.1),  # above
        _ptr(7000, 0.95, lo=0.9, hi=1.1),
    ]
    summary = compute_parametric_summary(records)
    ps = summary[7000]
    assert ps.out_of_limits == 2


def test_parametric_summary_multiple_tests_aggregated_separately():
    """Two distinct test_nums → two entries, independent stats."""
    records = [
        _ptr(100, 1.0, test_txt="VTH"),
        _ptr(100, 1.1, test_txt="VTH"),
        _ptr(200, 0.01, test_txt="ILK", units="A"),
        _ptr(200, 0.02, test_txt="ILK", units="A"),
    ]
    summary = compute_parametric_summary(records)
    assert set(summary.keys()) == {100, 200}
    assert summary[100].test_txt == "VTH"
    assert summary[200].test_txt == "ILK"
    assert summary[100].count == 2
    assert summary[200].count == 2


def test_parametric_summary_percentiles():
    """100 evenly-spaced values → p1, p50, p99 should align with positions."""
    records = [_ptr(9000, float(i)) for i in range(100)]
    summary = compute_parametric_summary(records)
    ps = summary[9000]
    # values are 0..99. With linear interpolation:
    # rank(p1) = 0.99 → value ≈ 0.99
    # rank(p50) = 49.5 → value = 49.5 (median exactly = 49.5)
    # rank(p99) = 98.01 → value ≈ 98.01
    assert ps.p1 == pytest.approx(0.99, rel=0.01)
    assert ps.p50 == pytest.approx(49.5, rel=1e-3)
    assert ps.p99 == pytest.approx(98.01, rel=0.01)


# ---------------------------------------------------------------------------
# Wafer map
# ---------------------------------------------------------------------------


def test_wafer_map_built_from_prr_coords():
    """A 3x3 grid of dies with mixed pass/fail. The wafer map's entries
    are sorted by (y, x) for row-major UI iteration."""
    records = []
    for y in range(3):
        for x in range(3):
            passed = (x + y) % 2 == 0  # checkerboard
            records.append(
                _prr(
                    hard_bin=1 if passed else 99,
                    passed=passed,
                    x=x,
                    y=y,
                    part_id=f"D{y}{x}",
                )
            )
    wm = build_wafer_map(records)
    assert isinstance(wm, WaferMap)
    assert len(wm.entries) == 9
    assert wm.extent == (0, 2, 0, 2)
    # Sort order: row-major (y, then x).
    assert (wm.entries[0].x, wm.entries[0].y) == (0, 0)
    assert (wm.entries[-1].x, wm.entries[-1].y) == (2, 2)
    # Pass count
    passed_count = sum(1 for e in wm.entries if e.passed)
    assert passed_count == 5  # (0,0),(0,2),(2,0),(2,2),(1,1)


def test_wafer_map_returns_none_when_no_coords():
    """PRRs without X/Y coords (packaged part test) → no wafer map."""
    records = [
        PRR(
            head_num=1,
            site_num=1,
            part_flg=0,
            num_test=1,
            hard_bin=1,
            soft_bin=1,
            x_coord=None,
            y_coord=None,
            test_t=0,
            part_id=f"P{i}",
            part_txt="",
            part_fix=b"",
        )
        for i in range(5)
    ]
    assert build_wafer_map(records) is None


def test_wafer_map_retest_keeps_last_result():
    """If two PRRs land at the same (x, y), the later one wins —
    matches retest semantics (operator retested a failed die)."""
    records = [
        _prr(hard_bin=99, passed=False, x=5, y=5, part_id="first"),
        _prr(hard_bin=1, passed=True, x=5, y=5, part_id="retest"),
    ]
    wm = build_wafer_map(records)
    assert wm is not None
    assert len(wm.entries) == 1
    e = wm.entries[0]
    assert e.passed is True
    assert e.hard_bin == 1
    assert e.part_id == "retest"


# ---------------------------------------------------------------------------
# Parser → summary round-trip
# ---------------------------------------------------------------------------


def test_parser_to_summary_round_trip():
    """Synthesize bytes via writer → parse → compute summaries.
    Verifies the parser + summary play together end-to-end after both
    PRs land. This is the critical integration test for the STDF stack."""
    records_in = [
        FAR(cpu_type=2, stdf_ver=4),
        _mir(lot_id="INT-TEST"),
        PIR(head_num=1, site_num=1),
        _ptr(100, 1.0, test_txt="VTH", lo=0.5, hi=1.5),
        _prr(hard_bin=1, passed=True, x=0, y=0, part_id="D1"),
        PIR(head_num=1, site_num=1),
        _ptr(100, 1.5, test_txt="VTH", lo=0.5, hi=1.5),
        _prr(hard_bin=1, passed=True, x=1, y=0, part_id="D2"),
        PIR(head_num=1, site_num=1),
        _ptr(100, 2.5, test_txt="VTH", lo=0.5, hi=1.5),  # out of limits
        _prr(hard_bin=99, passed=False, x=2, y=0, part_id="D3"),
    ]
    blob = write_records(records_in)
    parsed = list(parse_records(blob))

    # All in one pass — `records` is a list, so we can iterate twice.
    ys = compute_yield_summary(parsed)
    ps_dict = compute_parametric_summary(parsed)
    wm = build_wafer_map(parsed)

    assert ys.total_dut == 3
    assert ys.passed == 2
    assert ys.yield_pct == pytest.approx(2 / 3 * 100, rel=1e-3)
    assert ys.lot_id == "INT-TEST"

    assert 100 in ps_dict
    ps = ps_dict[100]
    assert ps.count == 3
    assert ps.out_of_limits == 1
    assert ps.units == "V"

    assert wm is not None
    assert len(wm.entries) == 3


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_parametric_summary_all_invalid_yields_nan_stats():
    """If every result is flagged invalid, count=0 + invalid=N + stats=NaN."""
    records = [_ptr(11000, 1.0, invalid=True), _ptr(11000, 2.0, invalid=True)]
    summary = compute_parametric_summary(records)
    ps = summary[11000]
    assert ps.count == 0
    assert ps.invalid == 2
    assert math.isnan(ps.mean)
    assert math.isnan(ps.std)
    assert ps.cpk is None

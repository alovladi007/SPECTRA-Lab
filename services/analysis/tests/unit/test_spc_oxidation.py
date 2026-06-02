"""Unit tests for the oxidation SPC statistics (Phase 2, item 7).

Before: the unified SPC roll-ups (/series, /violations, /dashboard,
/parameters) aggregated only diffusion + CVD; oxidation was silently excluded
and the dashboard hardcoded ``"oxidation": 0`` even when oxidation runs existed.

These tests pin the pure SPC math now used to chart oxidation: control limits,
process capability, and out-of-control detection are all DERIVED from the input
measurements (not constant), and an in-control series reports no violations.

The module is import-clean (no DB / ORM), so this test is CI-safe and never
registers the postgres-only oxidation tables on the shared metadata.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from app.routers.spc_oxidation import compute_spc_stats


def _series(values):
    """Build (timestamp, value) points one hour apart."""
    t0 = datetime(2026, 1, 1, 0, 0, 0)
    return [(t0 + timedelta(hours=i), v) for i, v in enumerate(values)]


def test_in_control_series_has_no_violations():
    # Tight spread around 100, generous tolerance → capable, in control.
    stats = compute_spc_stats(_series([100, 101, 99, 100, 102, 98]), target=100, tolerance=10)
    assert stats["sample_count"] == 6
    assert stats["violation_count"] == 0
    assert stats["latest_violation_time"] is None
    assert abs(stats["mean"] - 100) < 1.0
    assert stats["std_dev"] > 0
    assert stats["ucl"] > stats["mean"] > stats["lcl"]
    assert stats["usl"] == 110 and stats["lsl"] == 90
    assert stats["cp"] is not None and stats["cpk"] is not None


def test_outlier_is_flagged_out_of_control():
    # 11 tight points then a gross outlier — the outlier must exceed the UCL
    # computed from the rest.
    values = [100, 100, 101, 99, 100, 100, 101, 99, 100, 100, 101, 250]
    stats = compute_spc_stats(_series(values), target=100, tolerance=10)
    assert stats["violation_count"] >= 1
    # The last point (index 11) is the outlier and must be flagged.
    assert stats["violation_flags"][-1] is True
    assert stats["latest_violation_time"] is not None


def test_stats_vary_with_input_not_constant():
    """Two different datasets must produce different stats (proves real compute,
    not the old hardcoded exclusion / zeros)."""
    a = compute_spc_stats(_series([10, 11, 9, 10, 12]), target=10, tolerance=3)
    b = compute_spc_stats(_series([50, 70, 30, 90, 10]), target=50, tolerance=5)
    assert a["mean"] != b["mean"]
    assert a["std_dev"] != b["std_dev"]
    assert a["ucl"] != b["ucl"]
    # Wider spread relative to spec → worse capability.
    assert b["cpk"] < a["cpk"]


def test_capability_reflects_spread():
    tight = compute_spc_stats(_series([100, 100, 101, 99, 100]), target=100, tolerance=10)
    loose = compute_spc_stats(_series([100, 120, 80, 115, 85]), target=100, tolerance=10)
    assert tight["cpk"] > loose["cpk"]  # less variation = higher capability


def test_no_spec_limits_means_no_capability_but_still_control_limits():
    stats = compute_spc_stats(_series([5, 6, 4, 5, 7, 3]), target=None, tolerance=None)
    assert stats["usl"] is None and stats["lsl"] is None
    assert stats["cp"] is None and stats["cpk"] is None
    # Control limits are computed from the data regardless of spec limits.
    assert stats["ucl"] is not None and stats["lcl"] is not None


def test_empty_and_single_point_are_handled():
    empty = compute_spc_stats([], target=100, tolerance=10)
    assert empty["sample_count"] == 0
    assert empty["violation_count"] == 0
    assert empty["mean"] is None

    single = compute_spc_stats(_series([100]), target=100, tolerance=10)
    assert single["sample_count"] == 1
    assert single["std_dev"] == 0.0
    # No spread → no control limits → no violations (honest, not fabricated).
    assert single["ucl"] is None and single["lcl"] is None
    assert single["violation_count"] == 0

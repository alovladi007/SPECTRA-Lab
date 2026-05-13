"""STDF summary statistics — yield + parametric Cpk.

The parser yields raw STDF records; this module consumes them and
produces the metrics reliability engineers actually look at:

  - YieldSummary: total DUTs, pass/fail counts, yield %, bin histogram
  - ParametricSummary (per test): count, mean, std, min, max, p1/p50/p99,
    Cpk, count-in-limits / count-out-of-limits

These are the per-file numbers that drive every fab dashboard. The
functions are pure: they take an iterable of records (typically the
output of `parse_records()` or `STDFReader.records()`) and return
frozen dataclasses. No DB writes, no HTTP — the dataclasses are the
intermediate that an HTTP endpoint or persistence layer wraps.

Cpk note
--------
Cpk (process capability index) is the workhorse parametric metric in
semi reliability. The formula:

    Cpk = min((mean - lo_limit) / (3 * std),
              (hi_limit - mean) / (3 * std))

  - Both limits present → use the min of the two one-sided values.
  - One limit present → use just that side.
  - No limits → Cpk is undefined (None).

Cpk ≥ 1.33 is the typical "process is capable" gate; ≥ 1.67 is
"world-class." A negative Cpk means the process mean is outside the
spec window — the test is failing on average.

If the standard deviation is zero (all measurements identical), Cpk
is mathematically infinite; we return float('inf') as the
appropriate sentinel.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from statistics import mean as _mean
from statistics import median as _median
from statistics import stdev as _stdev
from typing import Dict, Iterable, List, Optional

from .records import MIR, PIR, PRR, PTR


# ---------------------------------------------------------------------------
# Yield summary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class YieldSummary:
    """Aggregate yield numbers for a single STDF file (or batch of records).

    `bin_counts` is a histogram of `hard_bin` values across all PRRs.
    Conventionally bin 1 is "pass" and higher bins are failure
    categories, but the platform doesn't bake that assumption in —
    consumers map bins to pass/fail using their own scheme. The
    explicit `passed` / `failed` counts come from PRR.passed (PART_FLG
    bit 3), which is the spec-authoritative pass/fail signal."""

    total_dut: int
    passed: int
    failed: int
    yield_pct: float  # passed / total_dut * 100, or 0.0 if total_dut == 0
    bin_counts: Dict[int, int]  # hard_bin → count
    # Provenance — pulled from the MIR if one is present, otherwise None.
    lot_id: Optional[str]
    part_typ: Optional[str]
    tstr_typ: Optional[str]
    # Wafer-map extent (None if no X/Y coords in the records).
    x_range: Optional[tuple[int, int]]
    y_range: Optional[tuple[int, int]]


def compute_yield_summary(records: Iterable) -> YieldSummary:
    """Walk an iterable of STDF records and compute the yield summary.

    Multi-pass through the iterable isn't possible (the parser is a
    generator) so we accumulate everything in a single linear scan.
    """
    total = 0
    passed = 0
    failed = 0
    bin_counts: Counter[int] = Counter()
    lot_id: Optional[str] = None
    part_typ: Optional[str] = None
    tstr_typ: Optional[str] = None
    x_vals: List[int] = []
    y_vals: List[int] = []

    for rec in records:
        if isinstance(rec, MIR):
            # Take the first MIR's provenance — there should only be one
            # per file, but if a stream concatenates files we use the
            # first as the canonical source.
            if lot_id is None:
                lot_id = rec.lot_id
                part_typ = rec.part_typ
                tstr_typ = rec.tstr_typ
        elif isinstance(rec, PRR):
            total += 1
            if rec.passed:
                passed += 1
            else:
                failed += 1
            bin_counts[rec.hard_bin] += 1
            if rec.x_coord is not None:
                x_vals.append(rec.x_coord)
            if rec.y_coord is not None:
                y_vals.append(rec.y_coord)

    yield_pct = (passed / total * 100.0) if total > 0 else 0.0
    x_range = (min(x_vals), max(x_vals)) if x_vals else None
    y_range = (min(y_vals), max(y_vals)) if y_vals else None
    return YieldSummary(
        total_dut=total,
        passed=passed,
        failed=failed,
        yield_pct=yield_pct,
        bin_counts=dict(bin_counts),
        lot_id=lot_id,
        part_typ=part_typ,
        tstr_typ=tstr_typ,
        x_range=x_range,
        y_range=y_range,
    )


# ---------------------------------------------------------------------------
# Parametric summary (per test)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParametricSummary:
    """Per-test parametric statistics computed across all PTR records
    with the same `test_num`.

    Fields:
      test_num    — the PTR's test number (programmer-assigned)
      test_txt    — human-readable name (first non-empty seen)
      units       — units string (first non-empty seen)
      count       — total valid (non-None) result values
      invalid     — count of PTRs whose test_flg marked the result invalid
      mean / std  — sample statistics over the valid results
      min / max   — extremes
      p1 / p50 / p99  — percentiles (using the linear interpolation
                        default from `statistics.quantiles`)
      lo_limit / hi_limit  — the test program's spec limits (first
                             non-None seen; should be consistent across
                             PTRs of the same test_num)
      cpk         — Cpk per the formula in the module docstring.
                    None if neither limit is set; float('inf') if std
                    is exactly zero with at least one limit.
      out_of_limits — count of results outside the spec window.
    """

    test_num: int
    test_txt: str
    units: str
    count: int
    invalid: int
    mean: float
    std: float
    min: float
    max: float
    p1: float
    p50: float
    p99: float
    lo_limit: Optional[float]
    hi_limit: Optional[float]
    cpk: Optional[float]
    out_of_limits: int


def _cpk(
    mean_value: float,
    std_value: float,
    lo_limit: Optional[float],
    hi_limit: Optional[float],
) -> Optional[float]:
    """Compute Cpk per the standard formula. Returns None when neither
    limit is set, float('inf') for zero-std with at least one limit."""
    if lo_limit is None and hi_limit is None:
        return None
    if std_value == 0.0:
        # Process variance is zero — Cpk is infinite by convention.
        return float("inf")
    sides: List[float] = []
    if lo_limit is not None:
        sides.append((mean_value - lo_limit) / (3.0 * std_value))
    if hi_limit is not None:
        sides.append((hi_limit - mean_value) / (3.0 * std_value))
    return min(sides)


def _percentile(values: List[float], p: float) -> float:
    """Linear-interpolation percentile, p in [0, 100]. Matches numpy's
    default behavior so consumers comparing against pandas/numpy get
    the same values."""
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    sorted_vals = sorted(values)
    rank = (p / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


@dataclass
class _PTRAggregator:
    """Per-test accumulator used internally by compute_parametric_summary.
    Mutable because we accumulate, then freeze into a ParametricSummary
    on emit."""

    test_num: int
    test_txt: str = ""
    units: str = ""
    results: List[float] = field(default_factory=list)
    invalid: int = 0
    lo_limit: Optional[float] = None
    hi_limit: Optional[float] = None

    def add(self, ptr: PTR) -> None:
        if ptr.result is None:
            self.invalid += 1
        else:
            self.results.append(ptr.result)
        # Take the first non-empty test_txt / units / limits — they
        # should be consistent across PTRs of the same test_num.
        if not self.test_txt and ptr.test_txt:
            self.test_txt = ptr.test_txt
        if not self.units and ptr.units:
            self.units = ptr.units
        if self.lo_limit is None and ptr.lo_limit is not None:
            self.lo_limit = ptr.lo_limit
        if self.hi_limit is None and ptr.hi_limit is not None:
            self.hi_limit = ptr.hi_limit


def compute_parametric_summary(records: Iterable) -> Dict[int, ParametricSummary]:
    """Walk records and return a dict mapping test_num → ParametricSummary.

    Multiple PTRs sharing the same test_num (one per DUT) are
    aggregated. The result is one summary per *parametric test*,
    which is exactly the granularity reliability engineers analyze:
    "what's the Vth distribution across this wafer?"
    """
    agg: Dict[int, _PTRAggregator] = {}

    for rec in records:
        if not isinstance(rec, PTR):
            continue
        if rec.test_num not in agg:
            agg[rec.test_num] = _PTRAggregator(test_num=rec.test_num)
        agg[rec.test_num].add(rec)

    out: Dict[int, ParametricSummary] = {}
    for test_num, a in agg.items():
        values = a.results
        if values:
            mean_value = _mean(values)
            std_value = _stdev(values) if len(values) > 1 else 0.0
            min_value = min(values)
            max_value = max(values)
            p1 = _percentile(values, 1)
            p50 = _median(values)
            p99 = _percentile(values, 99)
        else:
            # All invalid — keep the test entry so consumers can see
            # that this test had data but every result was flagged invalid.
            mean_value = std_value = min_value = max_value = float("nan")
            p1 = p50 = p99 = float("nan")
        out_of_limits = 0
        if a.lo_limit is not None:
            out_of_limits += sum(1 for v in values if v < a.lo_limit)
        if a.hi_limit is not None:
            out_of_limits += sum(1 for v in values if v > a.hi_limit)
        cpk_value = _cpk(mean_value, std_value, a.lo_limit, a.hi_limit) if values else None
        out[test_num] = ParametricSummary(
            test_num=test_num,
            test_txt=a.test_txt,
            units=a.units,
            count=len(values),
            invalid=a.invalid,
            mean=mean_value,
            std=std_value,
            min=min_value,
            max=max_value,
            p1=p1,
            p50=p50,
            p99=p99,
            lo_limit=a.lo_limit,
            hi_limit=a.hi_limit,
            cpk=cpk_value,
            out_of_limits=out_of_limits,
        )
    return out


# ---------------------------------------------------------------------------
# Wafer map
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WaferMapEntry:
    """One die's position + result on the wafer map."""

    x: int
    y: int
    hard_bin: int
    passed: bool
    part_id: str


@dataclass(frozen=True)
class WaferMap:
    """Wafer-map representation derived from PRRs with X/Y coords.

    `entries` is the per-die list. `extent` is (x_min, x_max, y_min, y_max).
    Consumers turn this into a 2D grid for display; a heatmap of
    pass/fail or bin code is the typical visualization.

    Bins per coordinate are last-write-wins — if the same (x, y) appears
    in multiple PRRs (e.g. retest), the most recent reading is kept.
    Reliability engineers typically retest only failing dice, so this
    matches the operational meaning.
    """

    entries: List[WaferMapEntry]
    extent: tuple[int, int, int, int]


def build_wafer_map(records: Iterable) -> Optional[WaferMap]:
    """Build a wafer map from PRR records' X/Y coords + bins.

    Returns None if no PRRs have valid X/Y coords (i.e. this isn't a
    wafer-test file, it's a packaged-part test where dies are
    serialized but not spatially located).
    """
    # Use a dict so later PRRs override earlier ones at the same coord
    # (retest semantics).
    by_coord: Dict[tuple[int, int], WaferMapEntry] = {}
    for rec in records:
        if not isinstance(rec, PRR):
            continue
        if rec.x_coord is None or rec.y_coord is None:
            continue
        entry = WaferMapEntry(
            x=rec.x_coord,
            y=rec.y_coord,
            hard_bin=rec.hard_bin,
            passed=rec.passed,
            part_id=rec.part_id,
        )
        by_coord[(rec.x_coord, rec.y_coord)] = entry

    if not by_coord:
        return None

    entries = sorted(by_coord.values(), key=lambda e: (e.y, e.x))
    xs = [e.x for e in entries]
    ys = [e.y for e in entries]
    return WaferMap(
        entries=entries,
        extent=(min(xs), max(xs), min(ys), max(ys)),
    )

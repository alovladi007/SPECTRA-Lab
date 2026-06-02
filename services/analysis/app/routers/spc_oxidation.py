"""Pure SPC statistics for oxidation thickness measurements.

No DB / framework imports, so it can be unit-tested in isolation (and importing
it never registers the postgres-only oxidation ORM tables on the shared
metadata, which would break the SQLite create_all tests). The SPC router
(app/routers/spc.py) does the org-scoped query for an oxidation recipe's runs
and feeds the measured thicknesses here.

This replaces the previous behaviour where the unified SPC roll-ups silently
EXCLUDED oxidation entirely — `/series`, `/violations`, `/dashboard` and
`/parameters` only aggregated diffusion + CVD, so every oxidation series was
invisible and the dashboard hardcoded ``"oxidation": 0``. Oxidation has real
measurement data (OxidationRun.measured_thickness_nm vs the recipe's
target_thickness_nm ± thickness_tolerance_nm), so it can be charted with genuine
SPC math rather than left out.

The statistics are standard individuals-chart (I-chart) SPC:

  control limits   mean ± 3·sigma   (sigma = sample standard deviation)
  out-of-control   a point outside [LCL, UCL]  (Western Electric rule 1)
  spec limits      target ± tolerance
  Cp               (USL - LSL) / (6·sigma)
  Cpk              min(USL - mean, mean - LSL) / (3·sigma)

Nothing here is hardcoded — every number is derived from the supplied points.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Sigma multiplier for individuals-chart control limits.
CONTROL_SIGMA = 3.0

# A point is (timestamp, measured_value).
Point = Tuple[Optional[datetime], float]


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _stddev(xs: Sequence[float], mean: float) -> float:
    """Sample standard deviation (ddof=1). 0.0 for fewer than 2 points."""
    n = len(xs)
    if n < 2:
        return 0.0
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return math.sqrt(var)


def compute_spc_stats(
    points: Sequence[Point],
    target: Optional[float] = None,
    tolerance: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute SPC statistics for one series of individual measurements.

    Args:
        points: chronological-ish list of ``(timestamp, value)``. Order does not
            affect the statistics; it only determines which timestamp is
            reported as the latest violation. Pass the raw measurements — this
            function does not reorder them.
        target: nominal/target value (recipe target thickness), or None.
        tolerance: symmetric spec tolerance, giving USL/LSL = target ± tolerance.

    Returns a dict with: mean, std_dev, ucl, lcl, target, usl, lsl, cp, cpk,
    sample_count, violation_flags (per-point bool, aligned with ``points``),
    violation_count, latest_violation_time.
    """
    values = [float(v) for _, v in points]
    n = len(values)

    if n == 0:
        return {
            "mean": None,
            "std_dev": None,
            "ucl": None,
            "lcl": None,
            "target": target,
            "usl": None,
            "lsl": None,
            "cp": None,
            "cpk": None,
            "sample_count": 0,
            "violation_flags": [],
            "violation_count": 0,
            "latest_violation_time": None,
        }

    mean = _mean(values)
    std_dev = _stddev(values, mean)

    # Control limits (individuals chart). Need spread to draw them.
    if std_dev > 0:
        ucl: Optional[float] = mean + CONTROL_SIGMA * std_dev
        lcl: Optional[float] = mean - CONTROL_SIGMA * std_dev
    else:
        ucl = lcl = None

    # Spec limits from target ± tolerance.
    usl: Optional[float] = None
    lsl: Optional[float] = None
    if target is not None and tolerance is not None:
        usl = float(target) + float(tolerance)
        lsl = float(target) - float(tolerance)

    # Process capability (only meaningful with spec limits and real spread).
    cp: Optional[float] = None
    cpk: Optional[float] = None
    if usl is not None and lsl is not None and std_dev > 0:
        cp = (usl - lsl) / (6.0 * std_dev)
        cpk = min(usl - mean, mean - lsl) / (3.0 * std_dev)

    # Out-of-control points: outside the control limits.
    violation_flags: List[bool] = []
    latest_violation_time: Optional[datetime] = None
    for (ts, _), value in zip(points, values):
        violated = ucl is not None and lcl is not None and (value > ucl or value < lcl)
        violation_flags.append(violated)
        if violated and ts is not None:
            if latest_violation_time is None or ts > latest_violation_time:
                latest_violation_time = ts

    return {
        "mean": mean,
        "std_dev": std_dev,
        "ucl": ucl,
        "lcl": lcl,
        "target": float(target) if target is not None else None,
        "usl": usl,
        "lsl": lsl,
        "cp": cp,
        "cpk": cpk,
        "sample_count": n,
        "violation_flags": violation_flags,
        "violation_count": sum(violation_flags),
        "latest_violation_time": latest_violation_time,
    }

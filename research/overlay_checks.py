"""Verify deterministic sampling study metadata, design grid and paired results."""

from itertools import product
import json
import math
from pathlib import Path

from research.alexandria import digest
from research.sources import ATLAS


def check_overlay():
    base = Path(__file__).resolve().parents[1]
    src = base / "apps/web/src/app/dashboard/research"
    # The published experiment predates later Studio changes to wafer.ts.
    producer = base / "research/tests/wafer_release/wafer.ts"
    data = json.loads((ATLAS / "overlay_study.json").read_bytes())
    n = data["n"]
    first = data["firstSeed"]
    if (
        n != 4096
        or first != 701391
        or data["sites"] != 213
        or data["audit"] != 208
        or data["engine"] != digest(producer)
        or data["generator"] != digest(src / "waferStudy.ts")
        or data["analysis"] != digest(base / "research/overlay_study.mjs")
    ):
        raise ValueError("Changed overlay experiment")
    budgets = [14, 20, 28, 36, 48, 60, 80, 100, 120]
    plans = ["information", "coverage", "alternating"]
    expected = product([1, 2, 3], [False, True], range(4), budgets, plans)
    for (order, robust, scenario, size, plan), row in zip(expected, data["rows"], strict=True):
        if (
            (order, scenario, size, plan)
            != (row["order"], row["scenario"], row["budget"], row["plan"])
            or row["robust"] is not robust
        ):
            raise ValueError("Unexpected sampling configuration")
        keys = ("rms", "peak95", "p95", "worst", "delta", "mcSE")
        if not all(math.isfinite(row[k]) for k in keys):
            raise ValueError("Non-finite wafer summary")
        if (
            not 0 < row["rms"] <= row["worst"]
            or not 0 < row["p95"] <= min(row["peak95"], row["worst"])
            or not first <= row["worstSeed"] < first + n
            or row["mcSE"] < 0
            or not 0 <= row["beat"] <= row["beat"] + row["ties"] <= n
            or not all(type(row[k]) is int for k in ("beat", "ties", "worstSeed"))
        ):
            raise ValueError("Invalid wafer errors or comparison counts")
        if plan == plans[0]:
            reference = row
            if (row["beat"], row["ties"], row["delta"], row["mcSE"]) != (0, n, 0, 0):
                raise ValueError("Inconsistent D-optimal reference")
        if (
            abs(row["rms"] - reference["rms"] - row["delta"]) > 1e-10
            or row["mcSE"] > (row["worst"] + reference["worst"]) / (2 * math.sqrt(n - 1))
            or (not row["beat"] and row["delta"] < 0)
            or (row["beat"] + row["ties"] == n and row["delta"] > 0)
        ):
            raise ValueError("Inconsistent paired change")

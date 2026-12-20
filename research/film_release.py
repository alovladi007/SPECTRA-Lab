"""Verify the geometry and order constraints of the finite coating study."""

import json
import math
from pathlib import Path

from research.alexandria import digest
from research.sources import ATLAS


def check_grid():
    optics = ATLAS / "optics.json"
    grid = json.loads((ATLAS / "film_grid.json").read_bytes())
    source = json.loads(optics.read_bytes())
    if (
        grid["kernel"] != digest(Path(__file__).with_name("film_grid.c"))
        or grid["code"] != digest(Path(__file__).with_name("film_grid.py"))
        or grid["source"] != digest(optics)
        or grid["subdivisions"] != 8
        or grid["tolerances"] != list(range(10))
        or grid["angle_caps"] != list(range(0, 71, 10))
        or grid["budgets"] != [100, 150, 200, 400]
        or len(grid["designs"]) != 20
    ):
        raise ValueError("Coating inputs changed")
    for design, original in zip(grid["designs"], source["designs"], strict=True):
        if design["films"] != original["films"] or len(design["rows"]) != 320:
            raise ValueError("Missing film combination")
        last = {}
        for i, (a, b, w, angle, x, y) in enumerate(design["rows"]):
            index, k = divmod(i, 4)
            j, tol = divmod(index, 10)
            cap = grid["angle_caps"][j]
            if not (
                10 <= a <= 200
                and 10 <= b <= 200
                and a + b <= grid["budgets"][k]
                and all(math.isfinite(d) and d * 8 == round(d * 8) for d in (a, b, x, y))
                and abs(x - a) <= tol
                and abs(y - b) <= tol
                and 0 <= w <= 1
                and type(angle) is int
                and 0 <= angle <= cap
            ):
                raise ValueError("Infeasible design or witness")
            # Greater disturbance or smaller thickness limits cannot improve
            # the minimum on nested grids.
            if (
                w < last.get((j - 1, tol, k), 0)
                or w < last.get((j, tol - 1, k), 0)
                or w > last.get((j, tol, k - 1), 1)
            ):
                raise ValueError("Inconsistent minimax sequence")
            last[j, tol, k] = w


def check_process():
    report = json.loads((ATLAS / "film_process.json").read_bytes())
    grid = json.loads((ATLAS / "film_grid.json").read_bytes())
    if (
        report["grid"] != digest(ATLAS / "film_grid.json")
        or report["source"] != grid["source"]
        or report["script"] != digest(Path(__file__).with_name("film_process.py"))
        or report["n"] != 4096
        or report["seed"] != 95314
        or report["modes"] != ["independent", "together", "opposite"]
        or report["limits"]
        != [0.025, 0.03, 0.04, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    ):
        raise ValueError("Wrong process model")
    for curve, design in zip(report["designs"], grid["designs"], strict=True):
        if curve["films"] != design["films"] or not 0 < curve["simulations"] <= 960:
            raise ValueError("Unexpected material order")
        seen = {}
        for i, (results, optimum) in enumerate(zip(curve["rows"], design["rows"], strict=True)):
            tol = (i // 4) % 10
            if len(results) != 3 or (tol == 0 and not results[0] == results[1] == results[2]):
                raise ValueError("Invalid zero-tolerance control")
            for m, (median, q95, q99, peak, idx, *hits) in enumerate(results):
                if (
                    not 0 <= median <= q95 <= q99 <= peak <= 1
                    or not 0 <= idx < report["n"]
                    or len(hits) != len(report["limits"])
                    or hits != sorted(hits)
                    or any(type(h) is not int or not 0 <= h <= report["n"] for h in hits)
                ):
                    raise ValueError("Invalid simulated distribution")
                if tol == 0 and i < 4 and (abs(peak - optimum[2]) > 1e-9 or median != peak):
                    raise ValueError("Deterministic control disagrees")
                key = (i // 40, tol, *optimum[:2], m if tol else 0)
                if seen.setdefault(key, results[m]) != results[m]:
                    raise ValueError("Repeated simulation changed")
        if len(seen) != curve["simulations"]:
            raise ValueError("Unexpected simulation count")

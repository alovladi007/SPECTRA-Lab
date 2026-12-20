"""Independently verify the main Studio wafer overlay analysis and equal-budget comparison."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from research.replay_fixed_audit import STRATEGIES, validate_design
from research.replay_numeric import check, compare
from research.replay_wafer_confirmation import TERMS, coefficients, fit, measurements, weighted_fit
from research.replay_wafer_plan import simulation, unique_fields


def describe(errors):
    length = np.sort(np.linalg.norm(errors, axis=1))
    return dict(
        rms=float(np.sqrt(np.mean(length**2))),
        median=float(length[(len(errors) - 1) // 2]),
        p95=float(length[math.ceil(len(errors) * 0.95) - 1]),
        peak=float(length[-1]),
    )


def vectors(errors):
    return [dict(dx=float(x), dy=float(y)) for x, y in errors]


def verify(data):
    a, rows = data["analysis"], data["rows"]
    n, radius, order = a["budget"], a["radius"], a["order"]
    robust, strategy = a["robust"], a["strategy"]
    compare("units", data["units"], dict(radius="mm", positions="mm", overlay="nm"))
    check(data["coordinates"] == "u = x/radius, v = y/radius", "Unexpected normalization")
    check(type(n) is int and 14 <= n <= min(120, len(rows) - 5), "Invalid budget")
    check(type(order) is int and order in (1, 2, 3) and radius in (100, 150), "Invalid geometry")
    check(type(robust) is bool and strategy in STRATEGIES, "Invalid estimator or plan")
    check(
        isinstance(rows, list)
        and len(rows) >= 24
        and all(set(r) == {"x", "y", "dx", "dy"} for r in rows),
        "Invalid sites",
    )
    xy, y = measurements(rows, radius)
    if data["source"] == "Simulation · seed 413":
        check(radius == 150, "Wrong simulation radius")
        compare("simulation", rows, list(simulation()))
    else:
        check(data["source"] == "Imported CSV", "Unexpected source")
    # Older exports used source order to break ties. Preserve their replay.
    candidates = list(range(len(rows)))
    if "designOrder" in data:
        check(data["designOrder"] == "y then x ascending", "Unknown design order")
        candidates.sort(key=lambda i: (xy[i, 1], xy[i, 0]))
    u, v = xy.T / radius
    x = np.stack([u ** (d - j) * v**j for d in range(order + 1) for j in range(d + 1)], axis=1)
    compare("terms", data["terms"], TERMS[: x.shape[1]])
    full, weights = weighted_fit(x[candidates], y[candidates], robust)
    residual = y - x @ full
    compare("coefficients", a["coeff"], coefficients(full))
    compare("weights", a["weights"], weights[np.argsort(candidates)].tolist())
    compare("residuals", a["residuals"], vectors(residual))
    compare("observed", a["raw"], describe(y))
    compare("fitted", a["fitted"], describe(residual))

    sectors = np.array(
        [min(5, math.floor((math.atan2(q or 0, p or 0) + math.pi) * 3 / math.pi)) for p, q in xy]
    )
    cv = np.empty_like(y)
    regions = []
    for k in range(6):
        test = sectors == k
        check(test.sum() >= 2, "Incomplete angular sector")
        train = [i for i in candidates if not test[i]]
        coeff = fit(x[train], y[train], robust)
        cv[test] = y[test] - x[test] @ coeff
        regions.append(dict(sector=k, sites=int(test.sum()), **describe(cv[test])))
    compare("angular folds", a["regions"], regions)
    compare("held-out errors", a["cv"], vectors(cv))
    compare("blocked", a["blocked"], describe(cv))

    def model(method, selection):
        check(isinstance(selection, list) and len(selection) == n, "Incorrect plan size")
        validate_design(method, selection, candidates, xy, x)
        c = fit(x[selection], y[selection], robust)
        return c, y - x @ c

    chosen = a["selection"]
    coeff, predicted = model(strategy, chosen)
    held = sorted(set(candidates).difference(chosen))
    compare("sparse coefficients", a["sparseCoefficients"], coefficients(coeff))
    compare("sparse residuals", a["predicted"], vectors(predicted))
    compare("unsampled", a["planning"], describe(predicted[held]))
    common = data["commonHoldout"]
    if common is None:
        return len(rows), None
    scores = common["scores"]
    check(len(scores) == len(STRATEGIES), "Missing comparison")
    by_strategy = {}
    remaining = set(candidates)
    for name, score in zip(STRATEGIES, scores, strict=True):
        check(score["strategy"] == name, "Wrong strategy order")
        selection = score["selection"]
        if strategy == name:
            compare("active selection", selection, chosen)
            by_strategy[name] = predicted
        else:
            by_strategy[name] = model(name, selection)[1]
        remaining.difference_update(selection)
    indices = sorted(remaining)
    compare("common indices", common["indices"], indices)
    for score in scores:
        method = score["strategy"]
        stats = describe(by_strategy[method][indices]) if indices else {}
        for key in ("rms", "p95"):
            compare(method + " " + key, score[key], stats.get(key))
    return len(rows), len(indices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        count, common = verify(
            json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields)
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        OSError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(str(exc))
    comparison = "no comparison supplied" if common is None else f"{common} common held-out sites"
    print(f"Verified {count} sites, six excluded sectors and the active design ({comparison})")

"""Reconstruct the Studio spatial audit and optionally link it to a confirmation."""

import argparse
import math
from pathlib import Path

import numpy as np

from research.replay_numeric import read_json
from research.replay_wafer_confirmation import (
    TERMS,
    UNITS,
    check,
    coefficients,
    compare,
    evaluate,
    fit,
    measurements,
    replay,
)

STRATEGIES = ("information", "coverage", "alternating")
BUDGETS = (14, 20, 28, 36, 48, 60, 80, 100, 120)


def reserve(xy, state):
    """Recreate the within-sector shuffle using exact integer arithmetic."""
    ordered = sorted(range(len(xy)), key=lambda i: tuple(xy[i]))
    groups = [[] for _ in range(6)]
    for i in ordered:
        x, y = xy[i]
        a = math.atan2(y or 0, x or 0) + math.pi
        groups[min(5, math.floor(3 * a / math.pi))].append(i)
    audit = []
    for sector, group in enumerate(groups):
        check(len(group) >= 2, "Insufficient marks in sector")
        for i in range(len(group) - 1, 0, -1):
            state = (1664525 * state + 1013904223) % (1 << 32)
            j = (state * (i + 1)) >> 32
            group[i], group[j] = group[j], group[i]
        take = max(1, (len(group) + 2) // 5)
        audit.extend(dict(index=i, sector=sector) for i in group[:take])
    held = {s["index"] for s in audit}
    return audit, [i for i in ordered if i not in held]


def validate_design(strategy, selection, candidates, xy, basis):
    """Check each greedy choice by directly solving the regularized design.

    The browser updates the inverse and leverages incrementally. A fresh
    solve can break numerical ties differently, especially before full rank.
    """
    pool = {i: j for j, i in enumerate(candidates)}
    sites = xy[candidates]
    x = basis[candidates]
    width = x.shape[1]
    gram = np.eye(width) * 1e-7
    d2 = np.full(len(x), np.inf)
    for k, mark in enumerate(selection):
        label = f"{strategy} step {k+1}"
        check(type(mark) is int and mark in pool, label + " repeated or unavailable site")
        chosen = pool.pop(mark)
        extra = k - width
        spread = extra >= 0 and (
            strategy == "coverage" or (strategy == "alternating" and extra % 2 == 0)
        )
        if spread:
            check(chosen == int(np.argmax(d2)), label + " space filling choice")
        else:
            # Whiten rows with a fresh Cholesky factor. The squared norm
            # equals x^T G^{-1} x without updating or forming the inverse.
            L = np.linalg.cholesky(gram)
            white = np.empty_like(x)
            for i in range(width):
                white[:, i] = (x[:, i] - (white[:, :i] * L[i, :i]).sum(axis=1)) / L[i, i]
            scores = (white**2).sum(axis=1)
            scores[d2 < 0] = -np.inf
            best = float(scores.max())
            check(
                math.isclose(scores[chosen], best, rel_tol=1e-6, abs_tol=1e-7),
                label + " information gain",
            )
        d2 = np.minimum(d2, ((sites - sites[chosen]) ** 2).sum(axis=1))
        d2[chosen] = -np.inf
        gram += np.outer(x[chosen], x[chosen])


def verify_link(data, confirmation, results, audit):
    replay(confirmation)
    p = confirmation["protocol"]
    check(confirmation["reference"] == data["source"], "Reference source differs")
    for k in ("seed", "radius", "order", "robust"):
        compare("locked " + k, p[k], data[k])
    compare("locked budget", p["budget"], data["selectedBudget"])
    r = results[p["strategy"], p["budget"]]
    rows = data["rows"]
    training = [rows[i] for i in r["selection"]]
    reserved = [rows[s["index"]] | dict(sector=s["sector"]) for s in audit]
    # These two exports share the original samples, with no rounding.
    check(p["training"] == training and p["reserved"] == reserved, "Locked measurements differ")
    check(p["frozen"] == r["coeff"], "Locked fit differs")


def verify(data, confirmation=None, *, one_budget=False):
    radius, order, robust = data["radius"], data["order"], data["robust"]
    check(type(order) is int and order in (1, 2, 3) and radius in (100, 150), "Invalid geometry")
    check(
        type(robust) is bool and type(data["seed"]) is int and 0 <= data["seed"] < 2**32,
        "Invalid settings",
    )
    check(data["metric"] in ("rms", "p95", "peak"), "Invalid audit metric")
    compare("units", data["units"], {k: v for k, v in UNITS.items() if k != "limit"})
    xy, y = measurements(data["rows"], radius)
    check(len(xy) >= 24, "Insufficient marks")
    audit, candidates = reserve(xy, data["seed"])
    compare("audit", data["audit"], audit)
    compare("candidates", data["candidates"], candidates)
    sizes = [n for n in BUDGETS if n <= len(candidates)]
    check(type(data["selectedBudget"]) is int and data["selectedBudget"] in sizes, "Invalid budget")
    if one_budget:
        sizes = [data["selectedBudget"]]
    compare("sizes", data["sizes"], sizes)
    held = [r["index"] for r in audit]
    sectors = np.array([r["sector"] for r in audit])
    u, v = xy.T / radius
    basis = np.stack([u ** (d - j) * v**j for d in range(order + 1) for j in range(d + 1)], axis=1)
    compare("terms", data["terms"], TERMS[: basis.shape[1]])
    keys = [(p, n) for p in STRATEGIES for n in sizes]
    check(len(keys) == len(data["results"]), "Unexpected number of fits")
    results = dict(zip(keys, data["results"], strict=True))
    for strategy in STRATEGIES:
        path = results[strategy, sizes[-1]]["selection"]
        check(len(path) == sizes[-1], "Invalid design length")
        validate_design(strategy, path, candidates, xy, basis)
        for n in sizes:
            chosen = path[:n]
            c = fit(basis[chosen], y[chosen], robust)
            scores = evaluate(basis[held], y[held], c, sectors, 0)
            for r, i in zip(scores["residuals"], held, strict=True):
                r["index"] = i
            expected = dict(
                strategy=strategy, budget=n, selection=chosen, coeff=coefficients(c), **scores
            )
            compare(f"{strategy} {n}", results[strategy, n], expected)
    if confirmation is not None:
        verify_link(data, confirmation, results, audit)
    return len(results), len(held)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--confirmation", type=Path)
    args = parser.parse_args()
    try:
        linked = read_json(args.confirmation.read_bytes()) if args.confirmation else None
        if args.confirmation:
            check(isinstance(linked, dict), "Invalid confirmation")
        plans, held = verify(read_json(args.audit.read_bytes()), linked)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(str(exc))
    print(f"Verified {plans} fits and {held} reserved marks")
    if args.confirmation:
        print(f"Linked {len(linked['results'])} later wafers to the selected reference budget")

"""Check the reported wafer fits and scores using independent NumPy least squares.

The design and split are inputs here. Only required sites travel with the
confirmation, so the complete pool is unavailable for reselecting locations.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from research.replay_numeric import check, compare, numeric

TERMS = "1 u v u² uv v² u³ u²v uv² v³".split()
UNITS = dict(positions="mm", radius="mm", vectors="nm", coefficients="nm", limit="nm")


def measurements(rows, radius):
    check(0 < len(rows) <= 1500, "Invalid site count")
    values = [[r[k] for k in ("x", "y", "dx", "dy")] for r in rows]
    check(all(numeric(v) for row in values for v in row), "Invalid measurement")
    matrix = np.array(values, dtype=float)
    xy, obs = matrix[:, :2], matrix[:, 2:]
    check(np.all(np.linalg.norm(xy, axis=1) <= radius + 1e-6), "Site outside wafer")
    check(len(np.unique(xy, axis=0)) == len(xy), "Duplicate position")
    check(np.max(np.abs(obs)) <= 1e5, "Check overlay units")
    return xy, obs


def fit(x, y, robust):
    return weighted_fit(x, y, robust)[0]


def weighted_fit(x, y, robust):
    weights = np.ones(len(y))

    def solve():
        scale = np.sqrt(weights[:, None])
        coeff, _, rank, _ = np.linalg.lstsq(x * scale, y * scale, rcond=None)
        check(rank == x.shape[1], "Singular design")
        return coeff

    if robust:
        for _ in range(20):
            error = np.linalg.norm(y - x @ solve(), axis=1)
            median = np.sort(error)[(len(y) - 1) // 2]
            threshold = max(1e-7, 2.45 * median / math.sqrt(2 * math.log(2)))
            new = threshold / np.maximum(error, threshold)
            change = np.max(np.abs(new - weights))
            weights = new
            if change < 1e-5:
                break
    return solve(), weights


def summary(e):
    length = np.sort(np.linalg.norm(e, axis=1))
    return dict(
        n=len(e),
        rms=float(np.sqrt(np.mean(length**2))),
        peak=float(length[-1]),
        p95=float(length[math.ceil(0.95 * len(e)) - 1]),
        biasX=float(e[:, 0].mean()),
        biasY=float(e[:, 1].mean()),
    )


def evaluate(x, y, c, sectors, offset):
    e = y - x @ c
    return dict(
        **summary(e),
        residuals=[
            dict(index=i + offset, sector=int(sectors[i]), dx=float(dx), dy=float(dy))
            for i, (dx, dy) in enumerate(e)
        ],
        sectors=[dict(sector=i, **summary(e[sectors == i])) for i in range(6)],
    )


def coefficients(c):
    return dict(x=c[:, 0].tolist(), y=c[:, 1].tolist())


def site_summary(residuals, coords, sectors, offset):
    """Separate each mark's mean vector from the remaining wafer-to-wafer scatter."""
    values = np.stack(residuals)
    mean = values.mean(axis=0)
    centered = values - mean
    magnitudes = np.linalg.norm(mean, axis=1)
    total = np.sqrt(np.mean(np.sum(values**2, axis=2), axis=0))
    variation = np.sqrt(np.mean(np.sum(centered**2, axis=2), axis=0))
    return dict(
        totalRms=float(np.sqrt(np.mean(total**2))),
        meanVectorRms=float(np.sqrt(np.mean(magnitudes**2))),
        variationRms=float(np.sqrt(np.mean(variation**2))),
        sites=[
            dict(
                index=offset + i,
                sector=int(sectors[i]),
                x=float(x),
                y=float(y),
                meanX=float(mean[i, 0]),
                meanY=float(mean[i, 1]),
                meanMagnitude=float(magnitudes[i]),
                totalRms=float(total[i]),
                variationRms=float(variation[i]),
            )
            for i, (x, y) in enumerate(coords)
        ],
    )


def replay(data):
    p = data["protocol"]
    compare("protocol version", p["version"], 1)
    compare("units", data["units"], UNITS)
    n, radius, order = p["budget"], p["radius"], p["order"]
    check(type(n) is int and n == len(p["training"]) and 14 <= n <= 120, "Invalid budget")
    check(type(order) is int and order in [1, 2, 3] and radius in (100, 150), "Invalid geometry")
    check(type(p["robust"]) is bool and numeric(p["limit"]) and p["limit"] > 0, "Invalid model")
    check(p["strategy"] in ("coverage", "alternating", "information"), "Unknown strategy")
    check(type(p["seed"]) is int and 0 <= p["seed"] < 2**32, "Invalid seed")
    xy, ref = measurements(p["training"] + p["reserved"], radius)
    sectors = np.array(
        [
            min(5, math.floor(3 * (math.atan2(y or 0, x or 0) + math.pi) / math.pi))
            for x, y in xy[n:]
        ]
    )
    compare("sector labels", [s["sector"] for s in p["reserved"]], sectors.tolist())
    check(set(sectors) == set(range(6)), "Missing sector")
    u, v = xy.T / radius
    x = np.stack([u ** (d - j) * v**j for d in range(order + 1) for j in range(d + 1)], axis=1)
    compare("terms", data["terms"], TERMS[: x.shape[1]])
    frozen = fit(x[:n], ref[:n], p["robust"])
    compare("reference coefficients", p["frozen"], coefficients(frozen))
    check(1 <= len(data["results"]) <= 32, "Invalid batch size")
    errors = dict(transfer=[], refit=[])
    prior = [ref]
    scores = []
    changes = []
    for i, result in enumerate(data["results"], 1):
        label = f"wafer {i}"
        compare(label + " number", result["wafer"], i)
        coords, obs = measurements(result["rows"], radius)
        check(np.array_equal(coords, xy), label + " positions")
        check(
            not any(np.array_equal(obs, other) for other in prior),
            label + " duplicate measurements",
        )
        prior.append(obs)
        check(
            type(result["ignored"]) is int and 0 <= result["ignored"] <= 1500 - len(obs),
            label + " ignored",
        )
        refit = fit(x[:n], obs[:n], p["robust"])
        compare(label + " coefficients", result["coeff"], coefficients(refit))
        for key, c in (("transfer", frozen), ("refit", refit)):
            errors[key].append(obs[n:] - x[n:] @ c)
            audit = evaluate(x[n:], obs[n:], c, sectors, n)
            compare(label + " " + key, result[key], audit)
        # Thresholds and ties use the verified browser scores so numerical roundoff
        # in the independent decomposition cannot change a boundary decision.
        score = result["refit"]["rms"]
        change = score - result["transfer"]["rms"]
        compare(label + " change", result["change"], float(change))
        compare(label + " decision", result["meets"], score <= p["limit"])
        scores.append(score)
        changes.append(change)
    compare("meeting limit", data["withinLimit"], sum(z <= p["limit"] for z in scores))
    compare("worst wafer", data["worstWafer"], scores.index(max(scores)) + 1)
    compare("mean change", data["meanChange"], float(np.mean(changes)))
    # Older confirmations predate the optional site table.
    if "siteResiduals" in data:
        profile = None
        if len(scores) >= 2:
            profile = dict(version=1, wafers=len(scores), marks=len(sectors))
            for key, rows in errors.items():
                profile[key] = site_summary(rows, xy[n:], sectors, n)
        compare("siteResiduals", data["siteResiduals"], profile)
    return len(scores), len(sectors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    try:
        count, marks = replay(json.loads(args.export.read_bytes()))
    except (KeyError, ValueError, OSError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    print(f"Verified {count} wafers and {marks} reserved positions per wafer")

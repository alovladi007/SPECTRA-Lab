"""Verify a locked wafer plan and optionally its saved fingerprint and later measurements."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from research.replay_fixed_audit import BUDGETS, STRATEGIES, reserve, validate_design
from research.replay_numeric import check, compare, numeric
from research.replay_screen import equal
from research.replay_wafer_confirmation import UNITS, coefficients, fit, measurements, replay


def simulation():
    """Reproduce the seed-413 reference without depending on the browser generator."""
    state = 413

    def uniform():
        nonlocal state
        state = (1664525 * state + 1013904223) % (2**32)
        return state / 2**32

    def noise():
        return 0.28 * math.sqrt(-2 * math.log(1 - uniform())) * math.cos(math.tau * uniform())

    for y in range(-144, 145, 18):
        for x in range(-144, 145, 18):
            u, v = x / 150, y / 150
            r2 = u * u + v * v
            if r2 > 0.965:
                continue
            local = 2.2 * math.exp(-((u - 0.36) ** 2 + (v + 0.25) ** 2) / 0.04)
            outlier = uniform() < 0.035
            dx = 1.6 + 2 * u - 3.5 * v + 1.8 * u * v + 4.5 * u * r2 + local + noise() + 6 * outlier
            dy = -0.9 + 3.1 * u - 0.6 * v - 1.3 * u * u + 4.5 * v * r2 + noise() - 5 * outlier
            yield dict(x=x, y=y, dx=dx, dy=dy)


def unique_fields(pairs):
    result = dict(pairs)
    check(len(pairs) == len(result), "Duplicate JSON field")
    return result


def verify(raw, expected=None, confirmation=None):
    check(len(raw) <= 750000, "Oversize plan")
    fingerprint = sha256(raw).hexdigest()
    if expected is not None:
        check(fingerprint == expected, "Plan SHA-256 mismatch")
    data = json.loads(raw, object_pairs_hook=unique_fields)
    check(set(data) == {"format", "reference", "rows", "units", "protocol"}, "Unexpected fields")
    check(
        data["format"] == "SPECTRA-wafer-plan-v1" and data["units"] == UNITS,
        "Invalid format or units",
    )
    rows, p = data["rows"], data["protocol"]
    check(
        set(p)
        == {
            "version",
            "radius",
            "order",
            "robust",
            "seed",
            "strategy",
            "budget",
            "limit",
            "training",
            "reserved",
            "frozen",
        },
        "Unexpected protocol fields",
    )
    compare("version", p["version"], 1)
    order, radius, n = p["order"], p["radius"], p["budget"]
    check(type(order) is int and 1 <= order <= 3 and radius in (100, 150), "Invalid model geometry")
    check(type(p["robust"]) is bool and numeric(p["limit"]) and p["limit"] > 0, "Invalid settings")
    check(p["strategy"] in STRATEGIES and type(n) is int and n in BUDGETS, "Invalid plan")
    check(type(p["seed"]) is int and p["seed"] in (413, 701391, 2026, 317, 8197), "Invalid split")
    check(
        isinstance(rows, list)
        and 24 <= len(rows) <= 1500
        and all(set(row) == {"x", "y", "dx", "dy"} for row in rows),
        "Invalid site records",
    )
    xy, y = measurements(rows, radius)
    if data["reference"] == "Simulation · seed 413":
        check(radius == 150, "Wrong simulation diameter")
        compare("simulation", rows, list(simulation()))
    else:
        check(data["reference"] == "Imported CSV", "Unknown reference")
    audit, pool = reserve(xy, p["seed"])
    reserved = [rows[r["index"]] | dict(sector=r["sector"]) for r in audit]
    check(equal(p["reserved"], reserved), "Reserved marks differ")
    by_position = {(r["x"], r["y"]): i for i, r in enumerate(rows)}
    selected = [by_position[r["x"], r["y"]] for r in p["training"]]
    check(
        len(selected) == n and equal(p["training"], [rows[i] for i in selected]),
        "Training marks differ",
    )
    u, v = xy.T / radius
    basis = np.stack([u ** (d - j) * v**j for d in range(order + 1) for j in range(d + 1)], axis=1)
    validate_design(p["strategy"], selected, pool, xy, basis)
    compare("frozen fit", p["frozen"], coefficients(fit(basis[selected], y[selected], p["robust"])))
    if confirmation is not None:
        check(confirmation["planSha256"] == fingerprint, "Confirmation uses a different plan file")
        check(
            confirmation["reference"] == data["reference"] and equal(confirmation["protocol"], p),
            "Confirmation settings differ",
        )
        replay(confirmation)
    return fingerprint, n, len(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--sha256", help="Previously recorded plan digest")
    parser.add_argument("--confirmation", type=Path)
    args = parser.parse_args()
    try:
        check(args.plan.stat().st_size <= 750000, "Oversize plan")
        linked = None
        if args.confirmation:
            linked = json.loads(args.confirmation.read_bytes(), object_pairs_hook=unique_fields)
            check(isinstance(linked, dict), "Invalid confirmation")
        fingerprint, n, marks = verify(args.plan.read_bytes(), args.sha256, linked)
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        OverflowError,
        RecursionError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(str(exc))
    print(
        f"Verified {n} fit marks and {marks} reserved marks"
        + (" with confirmation" if linked else "")
    )
    print("Plan SHA-256", fingerprint)

"""Recreate the five Studio holdouts, verify fits and check every comparison cell."""

import argparse
from pathlib import Path

import numpy as np

from research.replay_fixed_audit import STRATEGIES, verify
from research.replay_numeric import read_json
from research.replay_wafer_confirmation import TERMS, UNITS, check, compare

SEEDS = [413, 701391, 2026, 317, 8197]


def replay(data):
    compare("version", data["version"], 1)
    units = {k: v for k, v in UNITS.items() if k != "limit"}
    compare("units", data["units"], units | {"errors": "nm"})
    splits = data["splits"]
    compare("split sequence", [s["seed"] for s in splits], SEEDS)
    settings = {k: splits[0][k] for k in ("order", "radius", "robust")}
    order = settings["order"]
    check(type(order) is int and order in (1, 2, 3), "Invalid order")
    terms = TERMS[: (order + 1) * (order + 2) // 2]
    metric = data["metric"]
    sets = []
    for split in splits:
        compare("settings", {k: split[k] for k in settings}, settings)
        full = dict(
            split,
            rows=data["rows"],
            units=units,
            terms=terms,
            metric=metric,
            selectedBudget=data["budget"],
        )
        verify(full, one_budget=True)
        sets.append({r["index"] for r in split["audit"]})
    compare("unique", data["unique"], len(set.union(*sets)))
    counts = [[len(s & t) for t in sets] for s in sets]
    compare("overlap", data["overlap"], counts)
    off_diagonal = [n for i, row in enumerate(counts) for n in row[i + 1 :]]
    compare("leastShared", data["leastShared"], min(off_diagonal))
    compare("mostShared", data["mostShared"], max(off_diagonal))

    # Exact ties are defined on the exported binary64 values after each
    # individual score has been checked with the independent decomposition.
    errors = np.array([[r[metric] for r in split["results"]] for split in splits], dtype=float)
    wins = (errors == errors.min(axis=1, keepdims=True)).sum(axis=0)
    summary = [
        dict(
            strategy=name,
            errors=v.tolist(),
            mean=float(v.mean()),
            min=float(v.min()),
            max=float(v.max()),
            wins=int(n),
        )
        for name, v, n in zip(STRATEGIES, errors.T, wins, strict=True)
    ]
    compare("summary", data["summary"], summary)
    return errors.size, len(set.union(*sets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    try:
        fits, unique = replay(read_json(args.export.read_bytes()))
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
    print(f"Verified {fits} fits and {unique} distinct reserved marks across five splits")

"""Rank composition-balanced decomposition routes without mixing energy references.

Alexandria PBE formation energies select reference mixtures. The proposed
structure has no released PBE formation energy. Recompute every term of
each selected reaction on a single potential before taking differences.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from research.alexandria import signature
from research.hulls import counts
from research.sources import ATLAS


def vector(composition, elements):
    c = counts(composition)
    if set(c) - set(elements):
        raise ValueError("Unbalanced elements")
    return np.array([c.get(e, 0) / sum(c.values()) for e in elements])


def routes(composition, rows):
    """Find the least costly mixture, then exclude one component at a time.

    Excluding only an entry permits other polymorphs. Every returned
    coefficient is an atom fraction. These are competing reactions, not
    estimates of the unreleased phase's energy.
    """
    elements = sorted(counts(composition))
    b = vector(composition, elements)
    m = np.column_stack([vector(row["composition"], elements) for row in rows])
    cost = np.array([r["formation"] for r in rows])

    def solve(exclude=None):
        bounds = [(0, 0 if i == exclude else None) for i in range(len(rows))]
        lp = linprog(cost, A_eq=m, b_eq=b, bounds=bounds, method="highs")
        if not lp.success:
            if lp.status == 2:
                return None
            raise ValueError(lp.message)
        if np.max(abs(m @ lp.x - b)) > 1e-8 or abs(lp.x.sum() - 1) > 1e-8:
            raise ValueError("Unbalanced reaction")
        return {i: float(y) for i, y in enumerate(lp.x) if y > 1e-10}

    best = solve()
    if not best:
        raise ValueError("Infeasible decomposition")
    paths = [best]
    for idx in best:
        alt = solve(idx)
        if alt and all(alt.keys() != other.keys() for other in paths):
            paths.append(alt)
    out = []
    for route in paths:
        fractions = {rows[i]["id"]: w for i, w in route.items()}
        out.append(
            dict(
                formation=sum(rows[i]["formation"] * w for i, w in route.items()),
                fractions=fractions,
            )
        )
    return sorted(out, key=lambda r: r["formation"])


def plan(root):
    reactions = {}
    use = {}
    all_runs = json.loads((ATLAS / "relax.json").read_text())
    with closing(
        sqlite3.connect(
            (root / "pbe/alexandria.sqlite").resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:
        db.row_factory = sqlite3.Row
        wanted = set()
        for r in all_runs:
            if r["consistent"]:
                el = sorted(set(r["nominal"]["structure"]["species"]))
                wanted.update(
                    "-".join(s)
                    for n in range(1, len(el) + 1)
                    for s in itertools.combinations(el, n)
                )
        query = (
            "SELECT id,formula,system,composition,sg,sites,formation,shard,ordinal FROM material NOT INDEXED WHERE formation IS NOT NULL AND system IN ("
            + ",".join("?" for _ in wanted)
            + ") ORDER BY id"
        )
        records = [dict(r) for r in db.execute(query, sorted(wanted))]
        for r in all_runs:
            if not r["consistent"]:
                continue
            target = signature(Counter(r["nominal"]["structure"]["species"]))
            group = [
                v
                for v in records
                if set(v["system"].split("-")) <= set(counts(target)) and v["composition"] != target
            ]
            seq = routes(target, group)
            ids = {x for s in seq for x in s["fractions"]}
            reactions[r["formula"]] = dict(composition=target, entries=len(group), routes=seq)
            use.update({v["id"]: v for v in group if v["id"] in ids})
    return dict(reactions=reactions, phases=use)


def collect(root, report):
    from research.verify_pairs import extract

    destination = root / "competition"
    destination.mkdir(exist_ok=True)
    requests = defaultdict(dict)
    for k, r in report["phases"].items():
        requests[r["shard"]][k] = r["ordinal"]
    for j, group in sorted(requests.items()):
        extract((root, j, group, destination))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    report = plan(args.root)
    (args.root / "competition.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        len(report["phases"]),
        [(k, r["sites"], r["shard"]) for k, r in report["phases"].items()],
        flush=True,
    )
    if args.collect:
        collect(args.root, report)

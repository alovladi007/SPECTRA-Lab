"""Recompute closed-system energy above hull from JARVIS bulk entries.

All weights are fractions of atoms. Only phases in the supplied release compete.
Counterfactual objectives are diagnostics, never substituted for source fields.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from research.audit import project, val
from research.sources import ATLAS, structures


def counts(key):
    return {e: int(n) for e, n in re.findall(r"([A-Z][a-z]?)([0-9]+)", key)}


def solve(comps, keys, target, costs):
    elements = tuple(comps[target])
    A = np.array([[comps[k].get(e, 0) / sum(comps[k].values()) for k in keys] for e in elements])
    b = A[:, keys.index(target)]
    result = linprog(costs, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    if not result.success or np.max(np.abs(A @ result.x - b)) > 1e-6:
        raise ValueError(f"Hull failed for {target}: {result.message}")
    return float(result.fun), [(k, round(float(w), 8)) for k, w in zip(keys, result.x) if w > 1e-7]


def reconstruct(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["composition"]].append(r)
    comps = {k: counts(k) for k in grouped}
    systems = defaultdict(list)
    for key, c in comps.items():
        systems[tuple(sorted(c))].append(key)
    objectives = ("formation", "total", "divided_total", "divided_formation")
    for k, group in grouped.items():
        for r in group:
            n = sum(comps[k].values())
            r["divided_total"] = r["total"] / n
            r["divided_formation"] = r["formation"] / n
    minima = {
        obj: {k: min(group, key=lambda r: r[obj]) for k, group in grouped.items()}
        for obj in objectives
    }
    for i, (system, targets) in enumerate(systems.items()):
        if i % 2000 == 0:
            print(i, len(systems), flush=True)
        keys = [
            k
            for size in range(1, len(system) + 1)
            for subset in itertools.combinations(system, size)
            for k in systems.get(subset, ())
        ]
        for target in targets:
            for obj in objectives:
                costs = [minima[obj][k][obj] for k in keys]
                if len(keys) == 1:
                    baseline, phases = costs[0], [(target, 1.0)]
                else:
                    baseline, phases = solve(comps, keys, target, costs)
                for r in grouped[target]:
                    delta = r[obj] - baseline
                    if delta < -1e-6:
                        raise ValueError("Material below computed hull")
                    r["above_" + obj] = round(max(0.0, delta), 8)
                    if obj == "formation":
                        r["mixture"] = [(minima[obj][k]["id"], w) for k, w in phases]


def normalization(rows):
    families = defaultdict(list)
    for r in rows:
        families[r["composition"]].append(r)
    out = {}
    for label, key in [("prior", "old_hull"), ("current", "hull")]:
        errors = []
        for k, family in families.items():
            n = sum(counts(k).values())
            if n == 1 or len(family) < 2:
                continue
            e = np.array([r["formation"] for r in family])
            if np.ptp(e) < 0.05:
                continue
            h = np.array([r[key] for r in family])
            errors.append([np.ptp(e - h), np.ptp(e / n - h)])
        x = np.array(errors)
        out[label] = dict(
            groups=len(errors),
            within_0_12_meV=(x <= 0.00012).sum(axis=0).tolist(),
            median_residual_meV=(1000 * np.median(x, axis=0)).tolist(),
        )
    return out


def evaluate(rows):
    out = {}
    for field in ("formation", "total", "divided_total", "divided_formation"):
        diff = np.array([abs(r["hull"] - r["above_" + field]) for r in rows])
        out[field] = dict(
            n=len(diff),
            median_absolute_eV=float(np.median(diff)),
            within_1_meV=int(np.sum(diff <= 0.001)),
            within_10_meV=int(np.sum(diff <= 0.01)),
        )
    return out


def main(root):
    pairs = json.loads((root / "pairs.json").read_text())
    paired = {r["id"]: r for r in pairs}
    rows = []
    skipped = 0
    for a in structures(root, "bulk"):
        r = project(a)
        del r["geometry"]
        r["total"] = val(a, "optb88vdw_total_energy")
        if None in (r["total"], r["formation"], r["hull"]):
            skipped += 1
            continue
        r["old_hull"] = paired.get(r["id"], {}).get("old_hull")
        rows.append(r)
    print(len(rows), skipped, flush=True)
    reconstruct(rows)
    (root / "hulls.json").write_text(json.dumps(rows, allow_nan=False))
    old = [r for r in rows if r["old_hull"] is not None]
    new = [r for r in rows if r["old_hull"] is None]
    result = dict(
        excluded=skipped,
        normalization=normalization(old),
        matched=evaluate(old),
        additional=evaluate(new),
        examples=[
            r
            for r in rows
            if r["id"]
            in {"JVASP-30", "JVASP-8169", "JVASP-1002", "JVASP-1174", "JVASP-107", "JVASP-39"}
        ],
    )
    (ATLAS / "hulls.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["additional"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)

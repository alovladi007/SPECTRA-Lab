"""Fit and evaluate a conditional conflict model from two verified SQL expansions."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from research.alexandria import digest
from research.sources import ATLAS

INPUTS = {
    "agree": "e7cd910f078407c90db6251cff8b963e60c7ec5ae424ada059e03079d1adb3f2",
    "mixed": "b52fa6730cfe9b270ffe1e2991c40bed8cf09935fe1a831d50dc4e468936c3e4",
}
FEATURES = [
    "Gap",
    "Distance to nearest gap limit",
    "Direct minus fundamental gap",
    "Reported hull",
    "Formation energy",
    "Element count",
    "Log atoms in reduced formula",
    "Largest atomic fraction",
    "Triclinic",
    "Monoclinic",
    "Orthorhombic",
    "Tetragonal",
    "Trigonal",
    "Hexagonal",
]
PENALTIES = (0.1, 1.0, 10.0, 100.0)


def system_split(key):
    system = "-".join(re.findall("[A-Z][a-z]?", key))
    return system, int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10


def features(row):
    gap, direct, hull, formation = (
        float(row[name]) for name in ("gap", "direct", "hull", "formation")
    )
    sg = int(row["sg"])
    if not 1 <= sg <= 230:
        raise ValueError("Invalid space group")
    atoms = list(map(int, re.findall("[0-9]+", row["composition"])))
    return [
        gap,
        min(gap - 0.5, 3 - gap),
        direct - gap,
        hull,
        formation,
        len(atoms),
        math.log(sum(atoms)),
        max(atoms) / sum(atoms),
        *[
            int(lo <= sg <= hi)
            for lo, hi in ((1, 2), (3, 15), (16, 74), (75, 142), (143, 167), (168, 194))
        ],
    ]


def dataset(agree, mixed):
    result = []
    excluded = Counter()
    for label, path in enumerate((agree, mixed)):
        which = ("agree", "mixed")[label]
        if digest(path) != INPUTS[which]:
            raise ValueError("Expected default near-direct 50 meV/atom " + which + " CSV")
        with path.open(newline="") as stream:
            for key, group in groupby(csv.DictReader(stream), key=lambda x: x["composition"]):
                rows = list(group)
                anchor = rows[0]
                if anchor["hit"] != "1":
                    excluded["minimumFails"] += 1
                elif float(rows[1]["formation"]) == float(anchor["formation"]):
                    excluded["tiedMinimum"] += 1
                else:
                    # Keep the nearest conflict (or next passing calculation)
                    # for inspection only. No alternative enters the design matrix.
                    witness = next((r for r in rows[1:] if r["hit"] == "0"), rows[1])

                    def values(r):
                        return [float(r[k]) for k in ("formation", "gap", "direct", "hull")]

                    result.append(
                        (
                            key,
                            *system_split(key),
                            label,
                            features(anchor),
                            anchor["id"],
                            int(anchor["sg"]),
                            values(anchor),
                            [witness["id"], int(witness["sg"]), *values(witness)],
                            int(anchor["n"]),
                            int(anchor["hits"]),
                        )
                    )
    if len({r[0] for r in result}) != len(result):
        raise ValueError("Duplicated composition")
    return sorted(result), dict(excluded)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def fit(x, y, penalty):
    # Newton updates for the summed logistic loss with an unpenalized intercept.
    weights = np.zeros(x.shape[1])
    ridge = np.eye(x.shape[1]) * penalty
    ridge[0, 0] = 0
    for _ in range(60):
        p = sigmoid(x @ weights)
        hessian = x.T @ (x * (p * (1 - p))[:, None]) + ridge
        step = np.linalg.solve(hessian, x.T @ (p - y) + ridge @ weights)
        weights -= step
        if np.max(np.abs(step)) < 1e-9:
            return weights
    raise ValueError("No convergence")


def report(y, p):
    return dict(
        n=len(y),
        positive=int(y.sum()),
        brier=float(np.mean((p - y) ** 2)),
        logLoss=float(
            -np.mean(np.where(y, np.log(np.maximum(p, 1e-15)), np.log(np.maximum(1 - p, 1e-15))))
        ),
        mean=float(p.mean()),
    )


def cluster_interval(y, p, base, systems):
    # Resample entire chemical systems. The model stays fixed.
    keys, inv = np.unique(systems, return_inverse=True)
    counts = np.bincount(inv)
    gains = np.bincount(inv, weights=(base - y) ** 2 - (p - y) ** 2)
    rng = np.random.default_rng(5713)
    samples = []
    for _ in range(2000):
        idx = rng.integers(len(keys), size=len(keys))
        samples.append(gains[idx].sum() / counts[idx].sum())
    return np.quantile(samples, [0.025, 0.975]).tolist()


def study(agree, mixed):
    rows, excluded = dataset(agree, mixed)
    systems = np.array([r[1] for r in rows])
    fold = np.array([r[2] for r in rows])
    y = np.array([r[3] for r in rows], float)
    raw = np.array([r[4] for r in rows], float)
    sg = np.array([r[6] for r in rows])
    train, val, test = fold >= 2, fold == 1, fold == 0
    parts = {"train": train, "validation": val, "test": test}
    splits = {
        k: dict(n=int(mask.sum()), systems=len(set(systems[mask])), positive=int(y[mask].sum()))
        for k, mask in parts.items()
    }
    if sum(r["systems"] for r in splits.values()) != len(set(systems)):
        raise ValueError("Chemical system leakage")
    center = raw[train].mean(axis=0)
    scale = raw[train].std(axis=0)
    scale[scale == 0] = 1
    x = np.column_stack([np.ones(len(y)), (raw - center) / scale])
    candidates = []
    for penalty in PENALTIES:
        beta = fit(x[train], y[train], penalty)
        score = report(y[val], sigmoid(x[val] @ beta))
        candidates.append((score["brier"], penalty, beta))
    _, penalty, beta = min(candidates, key=lambda r: (r[0], r[1]))
    prevalence = y[train].mean()
    hits = np.bincount(sg[train], weights=y[train], minlength=231)
    size = np.bincount(sg[train], minlength=231)
    sg_prior = (hits + 20 * prevalence) / (size + 20)
    truth = y[test]
    scores = sigmoid(x[test] @ beta)
    baselines = {"constant": np.full(len(truth), prevalence), "spaceGroup": sg_prior[sg[test]]}
    metrics = {k: report(truth, v) for k, v in {**baselines, "model": scores}.items()}
    intervals = {k: cluster_interval(truth, scores, v, systems[test]) for k, v in baselines.items()}
    order = np.argsort(-scores, kind="stable")
    deciles = [report(truth[i], scores[i]) for i in np.array_split(order, 10)]
    held = [rows[i] for i in np.flatnonzero(test)]
    ranking = [
        dict(
            key=held[i][0],
            system=held[i][1],
            id=held[i][5],
            sg=held[i][6],
            observed=held[i][3],
            anchor=held[i][7],
            witness=held[i][8],
            n=held[i][9],
            hits=held[i][10],
            score=float(scores[i]),
            prior=float(baselines["spaceGroup"][i]),
        )
        for i in order
    ]
    return dict(
        version=1,
        inputs=INPUTS,
        excluded=excluded,
        splits=splits,
        variables=FEATURES,
        center=center.tolist(),
        scale=scale.tolist(),
        weights=beta.tolist(),
        penalty=penalty,
        validation=[dict(brier=v, penalty=p) for v, p, _ in candidates],
        metrics=metrics,
        intervals=intervals,
        deciles=deciles,
        ranking=ranking,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("agree", type=Path)
    p.add_argument("mixed", type=Path)
    p.add_argument("--output", type=Path, default=ATLAS / "phase_triage.json")
    args = p.parse_args()
    data = study(args.agree, args.mixed)
    args.output.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    print(data["splits"], data["metrics"], data["intervals"], data["excluded"])

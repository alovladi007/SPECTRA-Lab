"""Evaluate frozen anchor predictions and alternative calculation weights on pinned Alexandria."""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import groupby
from pathlib import Path

import numpy as np

from research.alexandria import digest
from research.phase_risk import COLUMNS, CREDIT, DATABASE, SCREENS, WINDOWS, decision, trajectory
from research.phase_triage import INPUTS, dataset, features, report, system_split
from research.sources import ATLAS

MODEL = "6485173b37f5bfabfdf8f323b0c0275778685cc76cf5c458b4e760dbba5e322b"
OUTPUT = ATLAS / "phase_transfer.json"
LIMITS = WINDOWS[1:]
SCALES = [10, 25, 50]
METHODS = ["Equal rows", "Equal space groups"] + [f"Exponential · {s} meV/atom" for s in SCALES]


def mixtures(rows):
    groups = Counter(r[2] for r in rows)
    if any(sg is None or not 1 <= sg <= 230 for sg in groups):
        raise ValueError("Unknown space group")
    failed = [not decision(r, SCREENS[0]) for r in rows]
    delta = [1000 * (r[3] - rows[0][3]) for r in rows]
    schemes = [[1] * len(rows), [1 / groups[r[2]] for r in rows]]
    schemes.extend([math.exp(-d / scale) for d in delta] for scale in SCALES)
    return [
        sum(w for w, fail in zip(weights, failed, strict=True) if fail) / sum(weights)
        for weights in schemes
    ]


def controls(agree, mixed):
    rows, _ = dataset(agree, mixed)
    train = [r for r in rows if r[2] >= 2]
    prevalence = sum(r[3] for r in train) / len(train)
    sizes = Counter(r[6] for r in train)
    hits = Counter(r[6] for r in train if r[3])
    return prevalence, {i: (hits[i] + 20 * prevalence) / (sizes[i] + 20) for i in range(1, 231)}


def predict(anchor, model):
    raw = features(dict(zip(COLUMNS.split(","), anchor, strict=True)))
    z = model["weights"][0] + math.fsum(
        b * (x - m) / s
        for b, x, m, s in zip(
            model["weights"][1:], raw, model["center"], model["scale"], strict=True
        )
    )
    return 1 / (1 + math.exp(-max(-50, min(50, z))))


def collect(db, model, priors):
    # Select a superset of possible passes before sorting, keeping the spill bounded.
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("""CREATE TEMP TABLE candidate AS SELECT DISTINCT composition
        FROM material NOT INDEXED WHERE gap BETWEEN 0.5 AND 3 AND hull BETWEEN 0 AND 0.05""")
    query = f"""SELECT {COLUMNS} FROM material NOT INDEXED
        WHERE composition IN (SELECT composition FROM candidate)
        ORDER BY composition,formation,id"""
    test = {w: {} for w in LIMITS}
    labels = {}
    counts = {w: Counter() for w in LIMITS}
    for key, group in groupby(db.execute(query), lambda row: row[0]):
        rows = list(group)
        if len(rows) < 2:
            continue
        anchor = rows[0]
        system, fold = system_split(key)
        for w, (state, n, hits, _) in zip(LIMITS, trajectory(rows, SCREENS[0])[1:], strict=True):
            if state not in (2, 3):
                continue
            counts[w]["agree" if state == 2 else "mixed"] += 1
            if not decision(anchor, SCREENS[0]):
                counts[w]["minimumFails"] += 1
            elif anchor[3] == rows[1][3]:
                counts[w]["tiedMinimum"] += 1
            else:
                labels[key, w] = (anchor[1], n, hits)
                if fold == 0:
                    test[w][key] = (
                        system,
                        int(n != hits),
                        predict(anchor, model),
                        priors[anchor[2]],
                        *mixtures(rows[:n]),
                    )
    return test, counts, labels


def sql_check(db, labels):
    # Fresh candidate search via full scans, separate SQL predicates
    # and aggregation. Compare every eligible anchor, multiplicity and pass count.
    windows = ",".join(f"({w})" for w in LIMITS)
    sql = f"""WITH limits(w) AS (VALUES {windows}),
    keys AS (SELECT DISTINCT composition FROM material NOT INDEXED
             WHERE gap >= 0.5 AND gap <= 3 AND direct-gap BETWEEN 0 AND 0.0500000001
             AND hull BETWEEN 0 AND 0.05),
    family AS MATERIALIZED (
        SELECT m.composition AS k, m.id, m.formation AS e,
               MIN(m.formation) OVER part AS e0,
               COUNT(*) OVER part - COUNT(m.formation) OVER part AS missing,
               CASE WHEN m.gap IS NULL OR m.direct IS NULL OR m.hull IS NULL THEN NULL
                    ELSE (m.gap BETWEEN 0.5 AND 3 AND m.direct >= m.gap
                          AND m.direct-m.gap <= 0.0500000001 AND m.hull BETWEEN 0 AND 0.05)
               END AS pass
        FROM material m NOT INDEXED
        WHERE m.composition IN (SELECT composition FROM keys) WINDOW part AS (PARTITION BY m.composition))
    SELECT k,w,MAX(CASE WHEN e=e0 THEN id END),COUNT(*),SUM(pass)
    FROM family CROSS JOIN limits
    WHERE missing=0 AND (e-e0)*1000 <= w+1e-9
    GROUP BY k,w HAVING COUNT(*)>1 AND COUNT(pass)=COUNT(*)
        AND SUM(e=e0)=1 AND SUM((e=e0)*pass)=1"""
    remaining = labels.copy()
    for key, window, mid, n, hits in db.execute(sql):
        if remaining.pop((key, window), None) != (mid, n, hits):
            raise ValueError(f"SQL discrepancy at {key} {window}")
    if remaining:
        raise ValueError(f"SQL omitted {next(iter(remaining))}")


def summarize(cohort, prevalence):
    if not cohort:
        return None
    keys = sorted(cohort)
    systems, inv = np.unique([cohort[k][0] for k in keys], return_inverse=True)
    y, p, prior, *weights = np.array([cohort[k][1:] for k in keys]).T
    gain = (prior - y) ** 2 - (p - y) ** 2
    totals = np.column_stack(
        [np.bincount(inv, weights=x) for x in (np.ones(len(keys)), gain, *weights)]
    )
    rng = np.random.default_rng(5713)
    samples = np.empty((2000, 1 + len(weights)))
    for i in range(len(samples)):
        draw = totals[rng.integers(len(systems), size=len(systems))].sum(axis=0)
        samples[i] = draw[1:] / draw[0]
    intervals = np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()
    return dict(
        systems=len(systems),
        model=report(y, p),
        spaceGroup=report(y, prior),
        constant=report(y, np.full(len(y), prevalence)),
        gain=[float(gain.mean()), *intervals[0]],
        mixtures=[[float(x.mean()), *ci] for x, ci in zip(weights, intervals[1:], strict=True)],
        roster=hashlib.sha256("\n".join(keys).encode()).hexdigest(),
    )


def study(path, agree, mixed):
    if digest(path) != DATABASE or digest(ATLAS / "phase_triage.json") != MODEL:
        raise ValueError("Unexpected database or fitted model")
    model = json.loads((ATLAS / "phase_triage.json").read_bytes())
    risk = json.loads((ATLAS / "phase_risk.json").read_bytes())
    prevalence, priors = controls(agree, mixed)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        test, counts, labels = collect(db, model, priors)
        print(len(labels), "pairs, running independent audit", flush=True)
        sql_check(db, labels)
    original = {r["key"]: r for r in model["ranking"]}
    if test[50].keys() != original.keys():
        raise ValueError("Changed test membership")
    for k, r in original.items():
        system, y, score, prior, *_ = test[50][k]
        if (
            (system, y) != (r["system"], r["observed"])
            or labels[k, 50] != (r["id"], r["n"], r["hits"])
            or max(abs(score - r["score"]), abs(prior - r["prior"])) > 1e-11
        ):
            raise ValueError("Changed prediction at " + k)
    common = set.intersection(*(set(group) for group in test.values()))
    cells = []
    for i, w in enumerate(LIMITS, 1):
        for j, name in enumerate(("agree", "mixed"), 2):
            if counts[w][name] != sum(b[i]["counts"][j] for b in risk["cells"][0]):
                raise ValueError(f"Population mismatch at {w}")
        group = test[w]
        cells.append(
            dict(
                window=w,
                population=dict(counts[w]),
                all=summarize(group, prevalence),
                common=summarize({k: group[k] for k in common}, prevalence),
                new=(
                    summarize({k: group[k] for k in group.keys() - original.keys()}, prevalence)
                    if w > 50
                    else None
                ),
            )
        )
    return dict(
        version=1,
        database=DATABASE,
        modelHash=MODEL,
        inputs=INPUTS,
        credit=CREDIT,
        rule=SCREENS[0],
        methods=METHODS,
        trainingWindow=50,
        primary=[25, 100],
        bootstrap=dict(draws=2000, seed=5713, unit="element set"),
        checked=len(labels),
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("database", "agree", "mixed"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = study(args.database, args.agree, args.mixed)
    payload = json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    if args.check:
        if OUTPUT.read_bytes() != payload.encode("utf-8"):
            raise ValueError("Transfer study has changed")
    else:
        OUTPUT.write_text(payload)
    print(result["checked"], "eligible composition-window pairs verified by SQL")

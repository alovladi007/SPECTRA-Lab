"""Estimate a single window-specific intercept on training compositions only."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np

from research.alexandria import digest
from research.phase_transfer import predict, sql_check
from research.phase_transfer_rows import QUERY, eligible, partition
from research.phase_triage import cluster_interval, report, system_split
from research.replay_numeric import check, compare
from research.replay_phase_transfer import SHA, reference
from research.sources import ATLAS

OUTPUT = ATLAS / "phase_calibration.json"
NAMES = ("model", "spaceGroup", "constant")


def adjusted(p, offset):
    return 1 / (1 + (1 - p) / p * np.exp(-offset))


def fit(p, y):
    """Bisect the monotone likelihood score and cross-check with Newton iteration."""
    check(len(p) == len(y) > 0 and np.all((p > 0) & (p < 1)), "Invalid predictions")
    rate = y.mean()
    check(0 < rate < 1 and np.all((y == 0) | (y == 1)), "Need both classes")
    lo, hi = -60.0, 60.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if adjusted(p, mid).mean() < rate:
            lo = mid
        else:
            hi = mid
    offset = (lo + hi) / 2
    logits = np.log(p) - np.log1p(-p)
    other = 0.0
    for _ in range(30):
        q = 1 / (1 + np.exp(-logits - other))
        if abs(q.mean() - rate) < 1e-14:
            break
        other += (rate - q.mean()) / (q * (1 - q)).mean()
    check(abs(other - offset) < 1e-10, "Offset solvers disagree")
    check(abs(adjusted(p, offset).mean() - rate) < 1e-12, "Training rate mismatch")
    return offset


def collect(db, model, windows):
    rows = {w: {} for w in windows}
    labels = {}
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA temp_store=MEMORY")
    for key, source in groupby(db.execute(QUERY), itemgetter("composition")):
        family = list(source)
        if len(family) < 2:
            continue
        anchor = family[0]
        system = anchor["system"]
        fold = partition(system)
        check((system, fold) == system_split(key), "Partition mismatch")
        score = None
        for w in windows:
            subset = eligible(family, w)
            if not subset:
                continue
            hits = sum(r["hit"] for r in subset)
            labels[key, w] = (anchor["id"], len(subset), hits)
            if fold == 1:
                continue
            if score is None:
                score = predict(
                    tuple(
                        anchor[k]
                        for k in (
                            "composition",
                            "id",
                            "sg",
                            "formation",
                            "gap",
                            "direct",
                            "hull",
                            "shard",
                            "ordinal",
                        )
                    ),
                    model,
                )
            rows[w][key] = (system, fold, int(hits < len(subset)), score, anchor["sg"])
    db.row_factory = None
    sql_check(db, labels)
    return rows, len(labels)


def priors(rows):
    counts = defaultdict(Counter)
    n = hits = 0
    for _, fold, y, _, sg in rows.values():
        if fold >= 2:
            counts[sg][y] += 1
            n += 1
            hits += y
    rate = hits / n
    return rate, {i: (counts[i][1] + 20 * rate) / (20 + counts[i].total()) for i in range(1, 231)}


def roster(keys):
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def evaluate(rows, controls, cell):
    rate, sg = controls
    training = sorted(k for k, v in rows.items() if v[1] >= 2)
    test = sorted(k for k, v in rows.items() if v[1] == 0)
    original = cell["all"]
    check(roster(test) == original["roster"], "Held-out roster")
    systems = [rows[k][0] for k in test]
    check(not set(systems).intersection(rows[k][0] for k in training), "Element-set leak")

    def arrays(keys):
        return np.array([(rows[k][2], rows[k][3], sg[rows[k][4]], rate) for k in keys]).T

    target, *fit_p = arrays(training)
    offsets = [fit(p, target) for p in fit_p]
    y, *test_p = arrays(test)
    predictions = []
    metrics = {}
    for name, p, shift in zip(NAMES, test_p, offsets, strict=True):
        compare(name, report(y, p), original[name])
        q = adjusted(p, shift)
        predictions.append(q)
        metrics[name] = dict(offset=shift, **report(y, q))
    check(np.max(abs(predictions[2] - target.mean())) < 1e-12, "Prevalence mismatch")
    anchor = predictions[0]

    def gain(base):
        delta = float(((y - base) ** 2 - (y - anchor) ** 2).mean())
        return [delta, *cluster_interval(y, anchor, base, systems)]

    return dict(
        window=cell["window"],
        roster=roster(test),
        training=dict(n=len(training), positive=int(target.sum()), roster=roster(training)),
        adjusted=metrics,
        versusFrozen=gain(test_p[0]),
        versusSpaceGroup=gain(predictions[1]),
    )


def study(path):
    source = reference()
    check(digest(path) == source["database"], "Unexpected PBE database")
    model = ATLAS / "phase_triage.json"
    check(digest(model) == source["modelHash"], "Unexpected frozen model")
    windows = [c["window"] for c in source["cells"]]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        rows, checked = collect(db, json.loads(model.read_bytes()), windows)
    check(checked == source["checked"], "Changed population")
    baseline = priors(rows[50])
    cells = [evaluate(rows[c["window"]], baseline, c) for c in source["cells"]]
    return dict(version=1, transfer=SHA, credit=source["credit"], cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = study(args.database)
    encoded = json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    if args.check:
        check(OUTPUT.read_bytes() == encoded.encode(), "Changed calibration results")
    else:
        OUTPUT.write_text(encoded, encoding="utf-8")
    for c in result["cells"]:
        print(
            c["window"],
            c["training"]["n"],
            c["adjusted"]["model"],
            c["versusFrozen"],
            c["versusSpaceGroup"],
        )

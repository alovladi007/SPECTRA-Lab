"""Forward replay under different label delays, training spans and refit times.

A delay of D days withholds the D calendar days immediately preceding a fit.
Only entire dates strictly before that cutoff are eligible. Identical training
sets share one fit and a given forecast uses only the features of that row.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
import time
import warnings

import numpy as np
import sklearn

from research.alexandria import digest
from research.secom_release import METHODS, ROOT
from research.secom_stability import daily_ranks
from research.sources import ATLAS
from research.yield_study import blocks, load, models

DELAYS = [0, 1, 3, 7, 14, 28]
SPANS = [0, 28, 14]
CADENCE = ["window", "week", "day"]


def plan(days):
    """Generate immutable date assignments without reading sensor or label data."""
    dates = np.unique(days)
    windows = {s: days[test[0]] for _, test in blocks(days) for s in np.unique(days[test])}
    anchors = {}
    for day in sorted(windows):
        week = date.fromisoformat(day).isocalendar()[:2]
        anchors[day] = [windows[day], anchors.setdefault(week, day), day]
    requests = defaultdict(list)
    policies = []
    for cadence in range(len(CADENCE)):
        for span in SPANS:
            for delay in DELAYS:
                policy = []
                for day in sorted(windows):
                    anchor = anchors[day][cadence]
                    cutoff = date.fromisoformat(anchor) - timedelta(days=delay)
                    begin = dates[0] if not span else (cutoff - timedelta(days=span)).isoformat()
                    tr = np.flatnonzero((days >= begin) & (days < cutoff.isoformat()))
                    if (
                        not len(tr)
                        or days[tr[-1]] >= day
                        or not np.array_equal(tr, np.arange(tr[0], tr[-1] + 1))
                    ):
                        raise ValueError("Invalid input chronology")
                    key = (int(tr[0]), int(tr[-1] + 1))
                    requests[key].append(day)
                    policy.append((anchor, key, day))
                policies.append((cadence, span, delay, policy))
    return requests, policies


def schedule(days):
    requests, policies = plan(days)
    runs = [(key, day) for key in sorted(requests) for day in sorted(set(requests[key]))]
    positions = {item: i for i, item in enumerate(runs)}
    profiles = [
        dict(
            cadence=CADENCE[c],
            span=span,
            delay=lag,
            anchors=[str(a) for a, _, _ in policy],
            rows=[positions[key, day] for _, key, day in policy],
        )
        for c, span, lag, policy in policies
    ]
    return requests, runs, profiles


def fit(rows, targets, tests):
    if set(targets) != {0, 1}:
        raise ValueError("Single-class training set")
    values = []
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Skipping features without any observed values.*",
            category=UserWarning,
        )
        for label, model in models().items():
            train, forecast = rows, tests
            if label == "missing":
                train, forecast = np.isnan(rows).astype(float), np.isnan(tests).astype(float)
            model.fit(train, targets)
            values.append(model.predict_proba(forecast)[:, 1])
    return values


def make(cache):
    x, y, d, ids = load(ROOT)
    if tuple(models()) != tuple(METHODS):
        raise ValueError("Method order changed")
    requests, runs, profiles = schedule(d)
    meta = dict(
        source=digest(ROOT / "secom.zip"),
        code=digest(Path(__file__)),
        model_code=digest(Path(__file__).with_name("yield_study.py")),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        methods=METHODS,
    )
    cache.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    results = {}
    for i, ((a, b), days) in enumerate(sorted(requests.items())):
        dates = sorted(set(days))
        future = np.flatnonzero(np.isin(d, dates))
        if d[b - 1] >= d[future[0]]:
            raise ValueError("Date overlap")
        path = cache / f"run-{a}-{b}.json"
        signature = dict(**meta, a=a, b=b, test_ids=ids[future].tolist())
        if not path.exists():
            values = fit(x[a:b], y[a:b], x[future])
            ranks = np.stack([daily_ranks(v, d[future], ids[future]) for v in values])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(dict(identity=signature, ranks=ranks.tolist()), allow_nan=False)
            )
            tmp.replace(path)
        saved = json.loads(path.read_bytes())
        if saved["identity"] != signature:
            raise ValueError("Incompatible feedback replay")
        ranks = np.array(saved["ranks"])
        for day in dates:
            mask = d[future] == day
            group = ids[future[mask]]
            orders = [group[np.argsort(row[mask])].tolist() for row in ranks]
            if not np.all(np.sort(ranks[:, mask], axis=1) == np.arange(1, len(group) + 1)):
                raise ValueError("Invalid within-day ranks")
            results[(a, b), day] = [
                str(day),
                str(d[a]),
                str(d[b - 1]),
                b - a,
                int(y[a:b].sum()),
                orders,
            ]
        if i % 5 == 0 or i + 1 == len(requests):
            print(
                i + 1,
                "of",
                len(requests),
                "unique training intervals",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    return dict(**meta, fits=len(requests), profiles=profiles, runs=[results[k] for k in runs])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    report = make(p.parse_args().cache)
    (ATLAS / "secom_feedback.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
    )

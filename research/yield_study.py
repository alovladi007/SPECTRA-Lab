"""Forward-chaining, calendar-day blocked evaluation on UCI SECOM."""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research.sources import ATLAS, SOURCES, verified


def load(root):
    with zipfile.ZipFile(verified(root, "secom")) as z:
        x = np.loadtxt(z.open("secom.data"))
        lines = z.read("secom_labels.data").decode().splitlines()
    y = np.array([int(line.split()[0]) for line in lines])
    times = np.array([datetime.strptime(line.split('"')[1], "%d/%m/%Y %H:%M:%S") for line in lines])
    if x.shape != (1567, 590) or set(y) != {-1, 1} or len(y) != len(x):
        raise ValueError("Unexpected SECOM schema")
    order = np.argsort(times, kind="stable")
    return (
        x[order],
        (y[order] == 1).astype(int),
        np.array([str(t.date()) for t in times[order]]),
        order + 1,
    )


def blocks(days):
    # Start after 40% of the distinct production days, refit four times.
    dates = np.unique(days)
    for period in np.array_split(dates[math.ceil(0.4 * len(dates)) :], 4):
        yield np.flatnonzero(days < period[0]), np.flatnonzero(np.isin(days, period))


def models():
    return {
        "trees": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            ExtraTreesClassifier(
                n_estimators=400,
                random_state=317,
                n_jobs=1,
                class_weight="balanced",
                min_samples_leaf=3,
            ),
        ),
        "linear": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000),
        ),
        "missing": LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
    }


def summarize(y, scores, days):
    # Bootstrap entire days (correlated observations). Models stay fixed.
    rng = np.random.default_rng(932)
    groups = [np.flatnonzero(days == d) for d in np.unique(days)]
    diffs = []
    for _ in range(500):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[idx])) > 1:
            diffs.append(average_precision_score(y[idx], scores[idx]) - y[idx].mean())
    return dict(
        ap=float(average_precision_score(y, scores)),
        auc=float(roc_auc_score(y, scores)),
        ap_minus_prevalence_ci=np.quantile(diffs, [0.025, 0.975]).tolist(),
    )


def run(root):
    x, y, days, ids = load(root)
    folds = []
    for train, test in blocks(days):
        if days[train[-1]] >= days[test[0]]:
            raise ValueError("Calendar overlap")
        result = dict(
            start=days[test[0]],
            end=days[test[-1]],
            train_end=days[train[-1]],
            train=len(train),
            train_fail=int(y[train].sum()),
            n=len(test),
            fail=int(y[test].sum()),
            metrics={},
            ranked={},
        )
        for label, estimator in models().items():
            features = np.isnan(x).astype(float) if label == "missing" else x
            estimator.fit(features[train], y[train])
            score = estimator.predict_proba(features[test])[:, 1]
            result["metrics"][label] = summarize(y[test], score, days[test])
            result["ranked"][label] = [
                [int(ids[test[i]]), int(y[test[i]]), float(score[i])]
                for i in np.argsort(-score, kind="stable")
            ]
            print(result["start"], label, result["metrics"][label], flush=True)
        folds.append(result)
    summary = dict(
        rows=len(x),
        sensors=x.shape[1],
        observed=int(np.isfinite(x).sum()),
        fail=int(y.sum()),
        first=days[0],
        last=days[-1],
        folds=folds,
        source=SOURCES["secom"],
    )
    (ATLAS / "secom.json").write_text(
        json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)

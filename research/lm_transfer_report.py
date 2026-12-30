"""Rebuild frozen out-of-shard scores, paired rank uncertainty and calibration."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
from importlib.metadata import version
from io import StringIO
from itertools import islice
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from research.alexandria import digest
from research.lm_transfer import HEADER, HOME, MODEL, SIZES, cohort
from research.screening_data import fold
from research.sources import ATLAS

# Test the largest completed, prespecified prefix. The choice of sample size
# depends only on completed inference batches. No ranking scores enter selection.
TIERS = (2048, 4096, 8192)
SCORES = HOME / "models/transfer/scores.csv.gz"
REPORT = ATLAS / "lm_transfer.json"
COLUMNS = ("base", "lora", "ngram", "combined")
BOOTSTRAPS = 2000
SEED = 914227


def select(path, n=None):
    """Freeze the largest complete tier. An explicit count is only an assertion."""
    if n is not None and n not in TIERS:
        raise ValueError("Unregistered test count")
    limit = 1 + sum(SIZES.values())
    with path.open("rb") as f:
        lines = list(islice(f, limit + 1))
    if len(lines) > limit:
        raise ValueError("Unexpected rows beyond the frozen cohort")
    # An interrupted final line is never counted, even when the last token
    # happens to be a valid number. Keep the chosen prefix byte-for-byte.
    if lines and not lines[-1].endswith(b"\n"):
        lines.pop()
    prefix = 1 + SIZES["calibration"]
    largest = max((size for size in TIERS if prefix + size <= len(lines)), default=None)
    if largest is None:
        raise ValueError("Incomplete score checkpoint")
    if n is not None and n != largest:
        raise ValueError(f"Largest complete test count is {largest}")
    return b"".join(lines[: prefix + largest])


def parse(raw, database=None):
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete score checkpoint")
    r = csv.reader(StringIO(raw.decode("utf8"), newline=""), strict=True)
    if next(r, None) != HEADER:
        raise ValueError("Wrong score columns")
    labels, scores = [], []
    seen, ids = set(), set()
    sample = None
    if database is not None:
        _, sample = cohort(database)
    for i, row in enumerate(r):
        if r.line_num != i + 2 or len(row) != len(HEADER) or i >= sum(SIZES.values()):
            raise ValueError("Invalid score rows")
        mid, system, shard, pos, formula, sg, y, part = row[:8]
        calibration = i < SIZES["calibration"]
        if (
            not mid
            or not formula
            or mid in ids
            or not system
            or system in seen
            or y not in ("0", "1")
            or fold(system) != int(calibration)
            or part != ("calibration" if calibration else "test")
            or not 0 < int(shard) < 58
            or int(pos) < 0
            or not 1 <= int(sg) <= 230
        ):
            raise ValueError(f"Invalid split or repeated system on line {i + 2}")
        if sample is not None and row[:8] != [str(v) for v in sample[i]]:
            raise ValueError(f"Source mismatch on line {i + 2}")
        ids.add(mid)
        seen.add(system)
        labels.append(int(y))
        scores.append(list(map(float, row[8:])))
    if len(labels) - SIZES["calibration"] not in TIERS or not np.isfinite(scores).all():
        raise ValueError("Incomplete or non-finite result")
    return np.array(labels), np.array(scores)


def fit(y, x, test):
    # Scaling and combination are fitted on calibration rows only.
    center, scale = x.mean(axis=0), x.std(axis=0)
    if (scale == 0).any() or len(set(y)) != 2:
        raise ValueError("Degenerate calibration split")
    calibration, probabilities, params = [], [], {}
    for i, name in enumerate(COLUMNS):
        columns = [i] if i < 3 else [0, 1, 2]
        z = ((x - center) / scale)[:, columns]
        regression = LogisticRegression(C=1, tol=1e-10, max_iter=1000).fit(z, y)
        coefs = np.zeros(3)
        coefs[columns] = regression.coef_[0] / scale[columns]
        intercept = regression.intercept_[0] - center @ coefs
        params[name] = {"intercept": float(intercept), "weights": coefs.tolist()}
        score = test @ coefs + intercept
        calibration.append(test[:, i] if i < 3 else score)
        probabilities.append(expit(score))
    return np.array(calibration), np.array(probabilities), params


class Ranking:
    """Group tied scores before computing AP and expected top-budget precision."""

    def __init__(self, y, score):
        self.order = np.argsort(-score, kind="stable")
        self.first = np.r_[0, np.flatnonzero(np.diff(score[self.order])) + 1]
        self.truth = y[self.order]
        self.n = len(y)

    def evaluate(self, weights, percentages=(10,)):
        weight = weights[self.order]
        positives = np.add.reduceat(weight * self.truth, self.first)
        counts = np.add.reduceat(weight, self.first)
        cum_n, cum_p = np.cumsum(counts), np.cumsum(positives)
        if not cum_p[-1]:
            raise ValueError("Cannot measure average precision without positive systems")
        ap = np.dot(positives, cum_p / np.maximum(cum_n, 1)) / cum_p[-1]
        reviews = {}
        for p in percentages:
            budget = max(1, self.n * p // 100)
            k = int(np.searchsorted(cum_n, budget))
            before = int(cum_p[k] - positives[k])
            needed = int(budget - (cum_n[k] - counts[k]))
            expected = before + needed * positives[k] / counts[k]
            reviews[str(p)] = {
                "budget": budget,
                "expected_hits": float(expected),
                "precision": float(expected / budget),
                "recall": float(expected / cum_p[-1]),
                "tied": int(counts[k]),
                "needed": needed,
            }
        return float(ap), reviews


def intervals(y, rankings, repeats):
    rng = np.random.default_rng(SEED)
    n = len(y)
    samples = np.empty((repeats, len(rankings), 2))
    for i in range(repeats):
        # Same sampled systems for every model. Calibration stays frozen.
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        for j, ranking in enumerate(rankings):
            ap, reviews = ranking.evaluate(w)
            samples[i, j] = ap, reviews["10"]["precision"]

    def bounds(v):
        a, b = np.quantile(v, [0.025, 0.975], axis=0).T
        return {"ap": a.tolist(), "precision10": b.tolist()}

    return {
        "replicates": repeats,
        "seed": SEED,
        "models": {k: bounds(samples[:, j]) for j, k in enumerate(COLUMNS)},
        "comparisons": {
            COLUMNS[i] + "_minus_" + COLUMNS[j]: bounds(samples[:, i] - samples[:, j])
            for i, j in [(1, 0), (1, 2), (3, 1), (3, 2)]
        },
    }


def reliability(y, p):
    bins = []
    for k in range(10):
        mask = np.minimum(9, (p * 10).astype(int)) == k
        if mask.any():
            bins.append(
                dict(
                    bin=k,
                    n=int(mask.sum()),
                    predicted=float(p[mask].mean()),
                    observed=float(y[mask].mean()),
                )
            )
    return bins


def summarize(y, x, split=SIZES["calibration"], repeats=BOOTSTRAPS):
    holdout = y[split:]
    if len(set(holdout)) != 2:
        raise ValueError("Degenerate test labels")
    scores, probabilities, calibration = fit(y[:split], x[:split], x[split:])
    ranks = [Ranking(holdout, s) for s in scores]
    models = {}
    for key, ranking, raw, p in zip(COLUMNS, ranks, scores, probabilities, strict=True):
        ap, budgets = ranking.evaluate(np.ones(len(holdout), dtype=int), [1, 2, 5, 10, 20, 50])
        if abs(ap - average_precision_score(holdout, raw)) > 1e-12:
            raise ValueError("AP implementations disagree")
        models[key] = {
            "ap": ap,
            "roc_auc": float(roc_auc_score(holdout, raw)),
            "brier": float(np.mean((p - holdout) ** 2)),
            "reliability": reliability(holdout, p),
            "calibration": calibration[key],
            "reviews": budgets,
        }
    return {
        "schema": "spectra.lm-transfer.v1",
        "calibration": {"n": split, "positive": int(y[:split].sum())},
        "test": {"n": len(holdout), "positive": int(holdout.sum())},
        "constant_brier": float(np.mean((y[:split].mean() - holdout) ** 2)),
        "models": models,
        "intervals": intervals(holdout, ranks, repeats),
    }


def report(raw, db):
    meta = json.loads((MODEL / "metrics.json").read_bytes())
    result = summarize(*parse(raw, db))
    result["provenance"] = {
        "database": json.loads((HOME / "release.json").read_bytes())["database_sha256"],
        "scores": hashlib.sha256(raw).hexdigest(),
        "checkpoint": meta["base"],
        **{
            k: meta[k]
            for k in (
                "revision",
                "train_rows",
                "train_systems",
                "weights_sha256",
                "data_sha256",
                "adapter_sha256",
                "config_sha256",
                "selected_epoch",
            )
        },
    }

    def rounded(obj):
        if isinstance(obj, float):
            return round(obj, 10)
        if isinstance(obj, dict):
            return {k: rounded(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rounded(v) for v in obj]
        return obj

    return (
        json.dumps(rounded(result), allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def run(args):
    if args.stage:
        if not args.database:
            raise ValueError("Supply the source database before publishing")
        raw = select(args.stage, args.test_count)
        result = report(raw, args.database)
        SCORES.parent.mkdir(parents=True, exist_ok=True)
        SCORES.write_bytes(gzip.compress(raw, mtime=0))
        REPORT.write_bytes(result)
    else:
        release = json.loads((HOME / "release.json").read_bytes())["artifacts"]
        for f in (SCORES, REPORT):
            if digest(f) != release[str(f.relative_to(HOME.parent))]:
                raise ValueError("Unverified input " + f.name)
        raw = gzip.decompress(SCORES.read_bytes())
        result = report(raw, args.database)
        if result != REPORT.read_bytes():
            raise ValueError("Frozen metrics changed")
    summary = json.loads(result)
    print(summary["test"], {k: v["ap"] for k, v in summary["models"].items()})
    print("Intervals", summary["intervals"]["comparisons"])
    print("Replay environment", {k: version(k) for k in ("numpy", "scipy", "scikit-learn")})
    print("Score file", digest(SCORES), "Report", digest(REPORT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, help="Rebuild the full deterministic system split")
    parser.add_argument("--stage", type=Path, help="Write a frozen evaluation from this checkpoint")
    parser.add_argument(
        "--test-count", type=int, choices=TIERS, help="Expect this largest complete test tier"
    )
    run(parser.parse_args())

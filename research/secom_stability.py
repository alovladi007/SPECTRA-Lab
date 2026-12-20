"""Forward-only sensitivity to training-day resampling for the existing SECOM replay.

Reproduce with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
Each draw resamples entire training dates and refits all preprocessing steps.
Neither test labels nor future dates are inputs to the fitting path.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import sklearn

from research.alexandria import digest
from research.sources import ATLAS, SOURCES
from research.yield_study import blocks, load, models

SEED = 820126
NAMES = ("trees", "linear", "missing")
DRAWS = 512


def daily_ranks(scores, days, ids):
    """One-based rank within the day, with source row as a deterministic tie break."""
    if not np.isfinite(scores).all() or not len(scores) == len(days) == len(ids):
        raise ValueError("Invalid scores or calendar")
    ranks = np.zeros(len(days), dtype=np.int16)
    for day in np.unique(days):
        at = np.flatnonzero(days == day)
        order = np.lexsort((ids[at], -scores[at]))
        ranks[at[order]] = np.arange(1, len(order) + 1)
    return ranks


def sample_days(train_days, train_labels, seed):
    rng = np.random.default_rng(seed)
    dates = np.unique(train_days)
    groups = [np.flatnonzero(train_days == day) for day in dates]
    for _ in range(100):
        sample = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(train_labels[sample])) == 2:
            return sample
    raise ValueError("Insufficient training-day variation")


def refit(train_x, train_y, train_days, test_x, test_days, ids, seed):
    if max(train_days) >= min(test_days):
        raise ValueError("Calendar overlap")
    sample = sample_days(train_days, train_y, seed)
    result = []
    for label, estimator in models().items():
        a, b = train_x[sample], test_x
        if label == "missing":
            a, b = np.isnan(a).astype(float), np.isnan(b).astype(float)
        estimator.fit(a, train_y[sample])
        scores = estimator.predict_proba(b)[:, 1]
        result.append(daily_ranks(scores, test_days, ids))
    return np.stack(result)


def signature():
    return {
        "study": digest(ATLAS / "secom.json"),
        "source": SOURCES["secom"][1],
        "model_code": digest(Path(__file__).with_name("yield_study.py")),
        "refit_code": digest(Path(__file__)),
        "seed": SEED,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "methods": list(NAMES),
    }


def train(root, cache, draws, fold_numbers):
    if tuple(models()) != NAMES:
        raise ValueError("Model definitions changed")
    x, y, d, ids = load(root)
    if not 1 <= draws <= DRAWS:
        raise ValueError("Invalid number of draws")
    cache.mkdir(exist_ok=True, parents=True)
    identity = signature()
    start = time.monotonic()
    for fold, (tr, te) in enumerate(blocks(d)):
        if fold not in fold_numbers:
            continue
        state = cache / f"window-{fold}.npz"
        ranks = np.zeros((draws, len(NAMES), len(te)), dtype=np.uint8)
        first = 0
        if state.exists():
            with np.load(state, allow_pickle=False) as stored:
                if identity != json.loads(str(stored["identity"])) or not np.array_equal(
                    stored["ids"], ids[te]
                ):
                    raise ValueError("Incompatible checkpoint")
                first = len(stored["ranks"])
                if first >= draws:
                    print(f"Window {fold} already has {first} draws", flush=True)
                    continue
                ranks[:first] = stored["ranks"]
        for j in range(first, draws):
            rank = refit(x[tr], y[tr], d[tr], x[te], d[te], ids[te], [SEED, fold, j])
            if rank.max() > 255 or rank.min() < 1:
                raise ValueError("Unexpected rank range")
            ranks[j] = rank
            if j % 8 == 0 or j + 1 == draws:
                tmp = state.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez(f, ranks=ranks[: j + 1], identity=json.dumps(identity), ids=ids[te])
                os.replace(tmp, state)
                print(
                    f"Window {fold} draw {j + 1}/{draws} elapsed {time.monotonic() - start:.1f}s",
                    flush=True,
                )


def build(root, cache):
    _, y, days, ids = load(root)
    report = json.loads((ATLAS / "secom.json").read_bytes())
    output = dict(**signature(), draws=DRAWS, windows=[])
    for fold, (tr, te) in enumerate(blocks(days)):
        ref = report["folds"][fold]
        with np.load(cache / f"window-{fold}.npz", allow_pickle=False) as stored:
            if signature() != json.loads(str(stored["identity"])) or not np.array_equal(
                stored["ids"], ids[te]
            ):
                raise ValueError("Training state mismatch")
            data = stored["ranks"]
        if data.shape != (DRAWS, len(NAMES), len(te)):
            raise ValueError("Incomplete refits")
        records = {}
        for name in NAMES:
            records[name] = {k: (t, s) for k, t, s in ref["ranked"][name]}
            if set(records[name]) != set(ids[te]) or any(
                records[name][i][0] != t for i, t in zip(ids[te], y[te])
            ):
                raise ValueError("Mismatched published forward cohort")
        window = []
        for day in np.unique(days[te]):
            idx = np.flatnonzero(days[te] == day)
            group = ids[te[idx]]
            ranks = data[:, :, idx]
            if not np.all(np.sort(ranks, axis=2) == np.arange(1, len(idx) + 1)):
                raise ValueError("Incomplete day")
            histograms = [
                [np.bincount(a, minlength=len(idx) + 1)[1:].tolist() for a in block.T]
                for block in ranks.transpose(1, 0, 2)
            ]
            window.append(dict(date=str(day), ids=group.tolist(), hist=histograms))
        output["windows"].append(window)
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--publish", action="store_true")
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--folds", type=int, choices=range(4), nargs="+", default=list(range(4)))
    args = p.parse_args()
    if args.publish:
        result = build(args.root, args.cache)
        (ATLAS / "secom_stability.json").write_text(
            json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
        )
    else:
        train(args.root, args.cache, args.draws, args.folds)


if __name__ == "__main__":
    main()

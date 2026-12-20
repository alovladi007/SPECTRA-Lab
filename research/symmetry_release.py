"""Score the selected head once on the unchanged holdout and export browser weights."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from research.alexandria import digest
from research.sources import ATLAS
from research.symmetry_rank import Cohort, DRAWS, SEED, identity, inputs, save

MODEL = Path(__file__).parent / "models" / "symmetry"


def choices(cohort, scores):
    # Candidates are ordered numerically by SG. Break exact ties by lower number.
    return np.array(
        [
            start + np.argmax(scores[start : start + count])
            for start, count in zip(cohort.starts, cohort.counts)
        ]
    )


def assess(cohort, selected):
    summary = cohort.summary()
    rates = cohort.rates[selected]
    maximum = np.maximum.reduceat(cohort.rates, cohort.starts)
    return dict(
        conditional=float(rates.mean()),
        overall=float((rates.sum() + summary["constant_sum"]) / summary["multi"]),
        optimal=int((rates == maximum).sum()),
    )


def interval(cohort, difference):
    rng = np.random.default_rng([SEED, 5000])
    counts = np.bincount(cohort.groups)
    total = np.bincount(cohort.groups, weights=difference)
    means = []
    for _ in range(4096):
        idx = rng.integers(len(counts), size=len(counts))
        means.append(total[idx].sum() / counts[idx].sum())
    return np.quantile(means, [0.025, 0.975]).tolist()


def export(root):
    fit = json.loads((root / "rank.json").read_bytes())
    if fit["identity"] != identity() or len(fit["heads"]) != DRAWS:
        raise ValueError("Missing or incompatible fit")
    selected = fit["history"][fit["selected"]]
    if selected["loss"] != min(v["loss"] for v in fit["history"]):
        raise ValueError("Validation selection mismatch")
    data, network = inputs(root)
    cohort = Cohort(data, [0], network)
    score = cohort.x @ np.asarray(selected["beta"])
    blind = np.add.reduceat(cohort.rates, cohort.starts) / cohort.counts
    head = choices(cohort, score)
    base = choices(cohort, cohort.baseline)
    diff = cohort.rates[head] - cohort.rates[base]
    summary = cohort.summary()
    test = dict(
        **summary,
        linear=assess(cohort, head),
        ensemble=assess(cohort, base),
        uniform=dict(
            conditional=float(blind.mean()),
            overall=float((blind.sum() + summary["constant_sum"]) / summary["multi"]),
        ),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        disagree=int((head != base).sum()),
        delta=float(diff.mean()),
        interval=interval(cohort, diff),
    )
    packed = np.asarray(fit["heads"], dtype="<f4")
    logits = cohort.x @ packed.astype(float).T
    symbols = network["elements"]
    cases = []
    for start, count in zip(cohort.starts, cohort.counts):
        rows = cohort.rows[start : start + count]
        formula = "".join(
            symbols[z] + (str(n) if n > 1 else "")
            for z, n in zip(rows[0, :12], rows[0, 12:24])
            if z
        )
        support = np.bincount(logits[start : start + count].argmax(axis=0), minlength=count)
        candidates = []
        for j, row in enumerate(rows):
            pos = start + j
            candidates.append(
                [
                    int(row[24]),
                    int(cohort.hits[pos]),
                    int(cohort.sizes[pos]),
                    round(float(cohort.baseline[pos]), 10),
                    round(float(score[pos]), 10),
                    int(support[j]),
                ]
            )
        cases.append([formula, candidates])
    if len(set(c[0] for c in cases)) != len(cases):
        raise ValueError("Duplicate formula")
    MODEL.mkdir(exist_ok=True)
    archive = MODEL / "rank-fit.json.gz"
    archive.write_bytes(gzip.compress((root / "rank.json").read_bytes(), mtime=0))
    result = dict(
        identity=identity(),
        archive=digest(archive),
        train=fit["train"],
        validation=fit["validation"],
        tuning=[[h["penalty"], h["loss"]] for h in fit["history"]],
        penalty=selected["penalty"],
        beta=selected["beta"],
        heads=base64.b64encode(packed.tobytes()).decode(),
        test=test,
        cases=cases,
    )
    print(test, flush=True)
    save(ATLAS / "symmetry.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    export(p.parse_args().root)

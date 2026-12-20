"""Rank alternative space groups for a fixed composition in Alexandria PBE.

The frozen network is the one distributed to the browser. Fit a linear
pairwise head to its penultimate activations and three mean scores. Give
each informative formula equal mass, independent of the number of comparisons.
Training refits condition on the frozen feature extractor and regularization.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from research.alexandria import digest
from research.sources import ATLAS

NETWORK = ATLAS / "ensemble.json"
INPUT = "90a34a8540049d800f8bc6be5bfd389f6270131a29c7d3e7b55eb21196683448"
PENALTIES = (1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001)
SEED = 123019
DRAWS = 256


def partition(data, split):
    """One candidate per (reduced formula, SG), with no tie-breaking by labels."""
    idx = np.flatnonzero(data[:, 25] == split)
    rows = data[idx]
    keys = np.ascontiguousarray(rows[:, :25]).view("V50").ravel()
    order = np.argsort(keys, kind="stable")
    rows = rows[order]
    different = (rows[1:, :24] != rows[:-1, :24]).any(axis=1)
    first = np.r_[0, 1 + np.flatnonzero(different | (rows[1:, 24] != rows[:-1, 24]))]
    sizes = np.diff(np.r_[first, len(rows)])
    hits = np.add.reduceat(rows[:, 26] * rows[:, 27], first)
    fractions = hits / sizes
    choices = rows[first, :25]
    starts = np.r_[0, 1 + np.flatnonzero((choices[1:, :24] != choices[:-1, :24]).any(axis=1))]
    counts = np.diff(np.r_[starts, len(first)])
    varying = np.maximum.reduceat(fractions, starts) > np.minimum.reduceat(fractions, starts)
    tied = (~varying) & (counts > 1)
    selected = np.repeat(varying, counts)
    desc = dict(
        rows=len(rows),
        formulas=len(starts),
        multi=int((counts > 1).sum()),
        tied=int(tied.sum()),
        constant_sum=float(fractions[starts[tied]].sum()),
        candidates=len(choices),
        ambiguous=int(((hits > 0) & (hits < sizes)).sum()),
        informative=int(varying.sum()),
        alternatives=int(selected.sum()),
    )
    return desc, choices[selected], counts[varying], hits[selected], sizes[selected]


def representations(rows, network):
    basis = []
    scores = []
    z = rows[:, :12]
    stoichiometry = rows[:, 12:24].astype(float)
    atoms = stoichiometry.sum(axis=1, keepdims=True)
    for model in network["models"]:
        w = {k: np.asarray(v) for k, v in model.items()}
        v = w["element.weight"][z]
        average = (v * stoichiometry[:, :, None]).sum(axis=1) / atoms
        a = np.column_stack((average, v.sum(axis=1), w["sg.weight"][rows[:, 24]]))
        for layer in ("0", "2", "4"):
            prefix = "readout." + layer + "."
            a = a @ w[prefix + "weight"].T + w[prefix + "bias"]
            if layer != "4":
                a *= expit(a)
            if layer == "2":
                basis.append(a)
        scores.append(expit(a))
    return np.column_stack([*basis, np.mean(scores, axis=0)])


class Cohort:
    def __init__(self, data, parts, network):
        chunks = []
        self.info = []
        for part in parts:
            desc, *arrays = partition(data, part)
            self.info.append(desc)
            chunks.append(arrays)
        self.rows, self.counts, self.hits, self.sizes = (np.concatenate(a) for a in zip(*chunks))
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.rates = self.hits / self.sizes
        self.systems, self.groups = np.unique(
            self.rows[self.starts, :12], axis=0, return_inverse=True
        )
        self.groups = self.groups.ravel()
        # Form every unequal pair, with preference for the higher joint hit rate.
        pairs = []
        for start, count in zip(self.starts, self.counts):
            a, b = np.triu_indices(count, k=1)
            pairs.append(np.stack((a + start, b + start)))
        a, b = np.hstack(pairs)
        gap = self.rates[a] - self.rates[b]
        mask = gap != 0
        self.better = np.where(gap > 0, a, b)[mask]
        self.worse = np.where(gap > 0, b, a)[mask]
        self.origin = np.searchsorted(self.starts, a[mask], side="right") - 1
        mass = abs(gap[mask])
        self.mass = mass / np.bincount(self.origin, weights=mass)[self.origin]
        self.x = np.concatenate(
            [
                representations(self.rows[i : i + 2048], network)
                for i in range(0, len(self.rows), 2048)
            ]
        )
        self.baseline = self.x[:, -1].copy()

    def summary(self):
        return dict(
            **{k: sum(d[k] for d in self.info) for k in self.info[0]},
            systems=len(self.systems),
            pairs=len(self.mass),
        )

    def weights(self, draw=None):
        if draw is None:
            return self.mass / len(self.starts)
        rng = np.random.default_rng([SEED, draw])
        n = len(self.systems)
        frequency = np.bincount(rng.integers(n, size=n), minlength=n)
        sampled = self.mass * frequency[self.groups[self.origin]]
        return sampled / sampled.sum()

    def loss(self, scores, weights):
        diff = scores[self.worse] - scores[self.better]
        return float(weights @ np.logaddexp(0.0, diff))

    def objective(self, beta, weights, penalty):
        scores = self.x @ beta
        diff = scores[self.worse] - scores[self.better]
        cost = float(weights @ np.logaddexp(0.0, diff)) + 0.5 * penalty * (beta @ beta)
        grad = weights * expit(diff)
        signed = np.bincount(self.worse, weights=grad, minlength=len(scores)) - np.bincount(
            self.better, weights=grad, minlength=len(scores)
        )
        return cost, self.x.T @ signed + penalty * beta

    def fit(self, penalty, draw=None, start=None):
        result = minimize(
            self.objective,
            np.zeros(self.x.shape[1]) if start is None else start,
            args=(self.weights(draw), penalty),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=800, ftol=1e-9, gtol=1e-6),
        )
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError(result.message)
        return result.x, int(result.nit)


def inputs(root):
    path = root / "training.npy"
    if digest(path) != INPUT:
        raise ValueError("Wrong Alexandria training array")
    return np.load(path, mmap_mode="r"), json.loads(NETWORK.read_bytes())


def identity():
    return dict(
        input=INPUT,
        network=digest(NETWORK),
        script=digest(Path(__file__)),
        seed=SEED,
        draws=DRAWS,
        penalties=list(PENALTIES),
        numpy=np.__version__,
    )


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def train(root):
    clock = time.monotonic()
    data, network = inputs(root)
    state = root / "rank.json"
    valid = Cohort(data, [1], network)
    print("Validation", valid.summary(), flush=True)
    train = Cohort(data, range(2, 10), network)
    print("Training", train.summary(), flush=True)
    scale = train.x.std(axis=0).clip(min=1e-6)
    train.x /= scale
    valid.x /= scale
    if state.exists():
        result = json.loads(state.read_bytes())
        if (
            result["identity"] != identity()
            or result["train"] != train.summary()
            or result["validation"] != valid.summary()
        ):
            raise ValueError("Incompatible ranking checkpoint")
    else:
        result = dict(
            identity=identity(),
            train=train.summary(),
            validation=valid.summary(),
            history=[],
            heads=[],
            iterations=[],
        )
        start = None
        for penalty in PENALTIES:
            beta, it = train.fit(penalty, start=start)
            loss = valid.loss(valid.x @ beta, valid.weights())
            print(
                "Validation loss", penalty, it, loss, round(time.monotonic() - clock, 1), flush=True
            )
            result["history"].append(
                dict(penalty=penalty, loss=loss, iterations=it, beta=(beta / scale).tolist())
            )
            start = beta
        result["selected"] = min(range(len(PENALTIES)), key=lambda j: result["history"][j]["loss"])
        save(state, result)
    best = result["history"][result["selected"]]
    print("Selected penalty", best["penalty"], flush=True)
    for draw in range(len(result["heads"]), DRAWS):
        beta, it = train.fit(best["penalty"], draw, start=np.array(best["beta"]) * scale)
        result["heads"].append((beta / scale).tolist())
        result["iterations"].append(it)
        if (draw + 1) % 4 == 0 or draw < 2:
            save(state, result)
            print(
                "Training-system refit",
                draw + 1,
                it,
                round(time.monotonic() - clock, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    train(p.parse_args().root)

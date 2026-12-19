"""Locked transfer test against Matbench experimental gaps, without fitting.

The benchmark gives composition only. Integrate the gap head over a fixed
space-group prior from the Alexandria training folds. Do not look up an
experimental structure or choose a space group using observed gap values.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from pymatgen.core import Composition
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from research.alexandria import digest
from research.sources import ATLAS

URL = "https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz"
SHA = "783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2"


def load(root):
    path = root / URL.split("/")[-1]
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as inp, tmp.open("wb") as out:
            shutil.copyfileobj(inp, out)
        if digest(tmp) != SHA:
            raise ValueError("Matbench content mismatch")
        tmp.replace(path)
    if digest(path) != SHA:
        raise ValueError("Matbench checksum mismatch")
    with gzip.open(path) as f:
        data = json.load(f)
    if data["columns"] != ["composition", "gap expt"] or len(data["data"]) != 4604:
        raise ValueError("Unexpected benchmark schema")
    return data["data"]


def infer(weights, counts, groups):
    """Use the same element sums as PyTorch, broadcasting over candidate SG."""
    w = {k: np.asarray(v, dtype=float) for k, v in weights.items()}
    e = w["element.weight"]
    if np.any(counts.sum(1) <= 0) or np.any(counts < 0):
        raise ValueError("Invalid proportions")
    combined = np.hstack((counts @ e / counts.sum(1, keepdims=True), (counts > 0) @ e))
    scores = []
    for i in range(0, len(combined), 64):
        c = combined[i : i + 64]
        x = np.concatenate(
            (
                np.broadcast_to(c[:, None, :], (len(c), len(groups), c.shape[1])),
                np.broadcast_to(w["sg.weight"][groups], (len(c), len(groups), 16)),
            ),
            axis=2,
        )
        for layer in (0, 2, 4):
            x = x @ w[f"readout.{layer}.weight"].T + w[f"readout.{layer}.bias"]
            if layer < 4:
                x *= expit(x)
        scores.append(expit(x[:, :, 0]))
    return np.vstack(scores)


def summary(y, z, system):
    k = max(1, len(y) // 10)
    top = np.argsort(-z, kind="stable")[:k]
    threshold = z >= 0.5
    return dict(
        n=len(y),
        systems=len(set(system)),
        positive=int(y.sum()),
        prevalence=float(y.mean()),
        ap=float(average_precision_score(y, z)),
        auc=float(roc_auc_score(y, z)),
        brier=float(np.mean((y - z) ** 2)),
        top=k,
        hits=int(y[top].sum()),
        tp=int(y[threshold].sum()),
        fp=int((1 - y[threshold]).sum()),
        fn=int(y[~threshold].sum()),
        tn=int((1 - y[~threshold]).sum()),
    )


def uncertainty(y, z, system):
    """Paired AP contrasts. Sample element sets, not individual rows."""
    groups, ix = np.unique(system, return_inverse=True)
    rng = np.random.default_rng(277)
    results = []
    for _ in range(1000):
        weights = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))[ix]
        if np.sum(y * weights) == 0 or np.sum((1 - y) * weights) == 0:
            continue
        a, b, c, d = [average_precision_score(y, v, sample_weight=weights) for v in z]
        results.append([a, a - b, a - c, a - np.average(y, weights=weights), d - b, d - a])
    return dict(
        zip(
            [
                "ap",
                "minus_uniform",
                "minus_electronegativity",
                "minus_prevalence",
                "blind_minus_uniform",
                "blind_minus_empirical",
            ],
            np.percentile(results, [2.5, 97.5], axis=0).T.tolist(),
        )
    )


def blind_models(folder):
    spec = json.loads((folder / "crystal.json").read_text())
    original = json.loads((ATLAS / "crystal.json").read_text())
    if not all(spec[k] == original[k] for k in ("train", "test", "validation", "seeds", "epochs")):
        raise ValueError("Different ablation training plan")
    models = []
    for seed in spec["seeds"]:
        path = folder / f"crystal-{seed}.npz"
        if digest(path) != spec["weights"][str(seed)]:
            raise ValueError("Ablation weights changed")
        with np.load(path, allow_pickle=False) as net:
            w = {k: v.astype(float).round(8).tolist() for k, v in net.items()}
            w["sg.weight"] = w["sg.weight"][:1]
            models.append(w)
        shutil.copyfile(path, ATLAS / f"blind-{seed}.npz")
    (ATLAS / "blind.json").write_text(
        json.dumps(dict(models=models, metrics=spec), allow_nan=False, separators=(",", ":")) + "\n"
    )
    return models


def run(root, folder):
    root.mkdir(exist_ok=True, parents=True)
    dataset = load(root)
    ensemble = json.loads((ATLAS / "ensemble.json").read_text())
    elements = ensemble["elements"]
    rows = []
    omitted = []
    for i, (formula, measured) in enumerate(dataset):
        c = Composition(formula).get_el_amt_dict()
        if len(c) > 12 or any(
            el not in elements or not ensemble["element_rows"][elements.index(el)] for el in c
        ):
            omitted.append(i)
            continue
        system = "-".join(sorted(c))
        group = int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10
        en = [float(el.X) for el in Composition(formula).elements]
        if not np.isfinite(en).all():
            raise ValueError("Missing electronegativity")
        rows.append(
            (
                i,
                group,
                system,
                int(measured >= 0.5),
                max(en) - min(en),
                [c.get(el, 0.0) for el in elements],
            )
        )
    indices, fold, system, y, contrast, x = map(np.asarray, zip(*rows))
    counts = np.array(ensemble["space_group_rows"])
    groups = np.nonzero(counts)[0]
    frequencies = counts[groups] / counts.sum()
    probs = np.mean([infer(weights, x, groups) for weights in ensemble["models"]], axis=0)
    models = blind_models(folder)

    def without_symmetry(counts):
        return np.mean([infer(w, counts, np.array([0])) for w in models], axis=0).ravel()

    blind = without_symmetry(x)
    empirical = probs @ frequencies
    uniform = probs.mean(1)
    report = dict(
        source=URL,
        sha256=SHA,
        ensemble_sha256=digest(ATLAS / "ensemble.json"),
        blind_sha256=digest(ATLAS / "blind.json"),
        rows=len(dataset),
        omitted=omitted,
        groups=len(groups),
        threshold=0.5,
        cohorts={},
    )
    known = [formula for formula, _ in ensemble["examples"]]
    refs = np.array(
        [
            [Composition(formula).get_el_amt_dict().get(el, 0.0) for el in elements]
            for formula in known
        ]
    )
    vector = np.mean([infer(w, refs, groups) for w in ensemble["models"]], axis=0)
    report["examples"] = [
        dict(
            formula=f, empirical=float(row @ frequencies), uniform=float(row.mean()), blind=float(v)
        )
        for f, row, v in zip(known, vector, without_symmetry(refs))
    ]
    for key, mask in [
        ("test", fold == 0),
        ("validation", fold == 1),
        ("train", fold >= 2),
        ("all", fold >= 0),
    ]:
        estimates = [v[mask] for v in (empirical, uniform, contrast, blind)]
        cohort = dict(
            blind=summary(y[mask], estimates[3], system[mask]),
            empirical=summary(y[mask], estimates[0], system[mask]),
            uniform=summary(y[mask], estimates[1], system[mask]),
            contrast_ap=float(average_precision_score(y[mask], estimates[2])),
            contrast_auc=float(roc_auc_score(y[mask], estimates[2])),
            prior_shifts=int(((empirical[mask] >= 0.5) != (uniform[mask] >= 0.5)).sum()),
        )
        if key == "test":
            cohort["ci"] = uncertainty(y[mask], estimates, system[mask])
        report["cohorts"][key] = cohort
        print(key, cohort, flush=True)
    # Keep row-level experimental labels in the local cache only.
    np.savez_compressed(
        root / "transfer.npz",
        index=indices,
        fold=fold,
        y=y,
        empirical=empirical,
        uniform=uniform,
        contrast=contrast,
    )
    (ATLAS / "transfer.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("blind", type=Path)
    args = p.parse_args()
    run(args.root, args.blind)

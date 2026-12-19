"""Composition ensemble diagnostics using unseen chemical systems."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from research.composition import ATLAS, WIDTH, CrystalNet, predict, targets, evaluate


def predictions(data):
    report = json.loads((ATLAS / "crystal.json").read_text())
    models = []
    for seed in report["seeds"]:
        with np.load(ATLAS / f"crystal-{seed}.npz", allow_pickle=False) as weights:
            net = CrystalNet()
            net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        models.append(predict(net.eval(), data))
    return np.mean(models, axis=0)


def run(root):
    torch.set_num_threads(1)
    data = torch.from_numpy(np.load(root / "training.npy"))
    test = data[data[:, -3] == 0]
    y = targets(test).numpy()
    scores = predictions(test)
    sizes = (test[:, :WIDTH].numpy() > 0).sum(axis=1)
    report = {}
    for name, mask in [
        ("one or two", sizes <= 2),
        ("three", sizes == 3),
        ("four or more", sizes >= 4),
    ]:
        report[name] = dict(n=int(mask.sum()), metrics=evaluate(y[mask], scores[mask]))
    # Evaluate a simple SG frequency prior learned on training only.
    train = data[data[:, -3] >= 2]
    sg = train[:, -4].numpy()
    prior = (np.bincount(sg, weights=targets(train)[:, 2].numpy(), minlength=231) + 1) / (
        np.bincount(sg, minlength=231) + 2
    )
    order = np.argsort(-scores[:, 2], kind="stable")
    top = order[: len(order) // 10]
    rng = np.random.default_rng(429)
    means = []
    _, groups = np.unique(test[:, :WIDTH].numpy(), axis=0, return_inverse=True)
    groups = groups.flatten()
    hits = np.bincount(groups[top], weights=y[top, 2], minlength=groups.max() + 1)
    counts = np.bincount(groups[top], minlength=len(hits))
    for _ in range(1000):
        sample = rng.integers(len(hits), size=len(hits))
        means.append(hits[sample].sum() / counts[sample].sum())
    null = []
    for _ in range(25):
        null.append(float(average_precision_score(rng.permutation(y[:, 2]), scores[:, 2])))
    report["controls"] = dict(
        test_systems=len(hits),
        top_decile_rows=len(top),
        hits=int(y[top, 2].sum()),
        cluster_95_interval=np.quantile(means, [0.025, 0.975]).tolist(),
        sg_only_ap=float(average_precision_score(y[:, 2], prior[test[:, -4].numpy()])),
        permuted_ap=float(np.mean(null)),
    )
    (ATLAS / "strata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["controls"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)

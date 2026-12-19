"""Create portable adapters, per-row predictions and paired model comparisons."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from research.alexandria import digest
from research.sources import ATLAS
from research.weights import MODELS

HOME = Path(__file__).resolve().parent / "models"


def paired(test, repeat=1000):
    """Reweight chemical systems, keeping ties and all rows in the same group together."""
    labels = np.array([int(r["target"]) for r in test])
    groups, inverse = np.unique([r["system"] for r in test], return_inverse=True)
    rng = np.random.default_rng(731)

    def prepare(key):
        score = np.array([float(r[key]) for r in test])
        if not np.all(np.isfinite(score)):
            raise ValueError("Invalid scores")
        order = np.argsort(-score, kind="stable")
        ends = np.r_[score[order][1:] != score[order][:-1], True]

        def ap(w):
            positives = np.cumsum((labels * w)[order])[ends]
            total = np.cumsum(w[order])[ends]
            precision = np.divide(positives, total, out=np.zeros(len(total)), where=total > 0)
            return np.dot(np.diff(positives, prepend=0), precision) / positives[-1]

        assert abs(ap(np.ones(len(labels))) - average_precision_score(labels, score)) < 1e-10
        return ap

    estimates = [prepare(key) for key in ("base", "lora", "ngram")]
    draws = []
    for i in range(repeat):
        w = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))[inverse]
        if np.dot(labels, w) > 0:
            a, b, c = [fn(w) for fn in estimates]
            draws.append([b, b - a, b - c])
    return dict(
        zip(
            ["lora_ap", "gain_over_base", "gain_over_ngram"],
            np.percentile(draws, [2.5, 97.5], axis=0).T.tolist(),
        )
    )


def publish(source, size):
    report = json.loads((source / "metrics.json").read_text())
    revision, expected = MODELS[size]
    if (report["revision"], report["weights_sha256"]) != (revision, expected):
        raise ValueError("Wrong base for adapter")
    if digest(source / "adapter_model.safetensors") != report["adapter_sha256"]:
        raise ValueError("Inconsistent adapter")
    with (source / "test.csv").open(newline="") as f:
        test = list(csv.DictReader(f))
    if len(test) != report["lora"]["n"] or len({r["id"] for r in test}) != len(test):
        raise ValueError("Invalid test cohort")
    report["bootstrap"] = paired(test)
    dest = HOME / size
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "adapter_model.safetensors", dest / "adapter_model.safetensors")
    (dest / "test.csv").write_text((source / "test.csv").read_text())
    report["test_sha256"] = digest(dest / "test.csv")
    config = json.loads((source / "adapter_config.json").read_text())
    config.update(base_model_name_or_path=report["base"], revision=revision)
    (dest / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    report["config_sha256"] = digest(dest / "adapter_config.json")
    (dest / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs=2, type=Path, help="0.5B and 1.5B output directories")
    args = p.parse_args()
    reports = [publish(d, size) for d, size in zip(args.runs, MODELS)]
    (ATLAS / "gap.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")

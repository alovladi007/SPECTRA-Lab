"""Replay the two archived PBE screening experiments without refitting an adapter.

The default runs the original base, adapter and character n-gram control.
Use --inputs-only with just the restored database, or --control-only for
the character baseline without loading any neural weights.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile

from research.alexandria import digest
from research.screening_data import SEED, split_and_digest
from research.weights import MODELS

HOME = Path(__file__).resolve().parents[1] / "models"
TOLERANCE = 1e-5
SPLITS = [
    "99597bbe3ef3102e48a883c324900a168259ddd7ca46a29acc8aa92bf14a6dd3",
    "032cd767c78812c1cd5975030da4cd516dbf64569e471953106f2698a389edfb",
    "89e60978e3e9e556a7f9c2c0dce7ba50f891fd1316db00638eaf007ec1d81c20",
]


def inputs(root, size):
    folder = HOME / size
    report = json.loads((folder / "metrics.json").read_bytes())
    if (report["revision"], report["weights_sha256"]) != MODELS[size] or report["seed"] != SEED:
        raise ValueError("Different screening release")
    for name, field in [
        ("adapter_model.safetensors", "adapter_sha256"),
        ("adapter_config.json", "config_sha256"),
        ("test.csv", "test_sha256"),
    ]:
        if digest(folder / name) != report[field]:
            raise ValueError(f"Different release file {name}")
    groups, fingerprint = split_and_digest(root / "pbe", 8192, 2048)
    if fingerprint != report["data_sha256"]:
        raise ValueError("Wrong screening input")
    # Independent fingerprints from the CSV loader before SQLite support.
    for rows, sha in zip(groups, SPLITS, strict=True):
        if hashlib.sha256(json.dumps(rows).encode()).hexdigest() != sha:
            raise ValueError("Changed prompts, labels or record order")
    train, valid, test = groups
    if size == "1.5B":
        train = [row for label in (0, 1) for row in [v for v in train if v[2] == label][:2048]]
        random.Random(SEED).shuffle(train)
        valid = valid[:1024]
    systems = [{row[3] for row in part} for part in (train, valid, test)]
    if (
        len(set.union(*systems)) != sum(map(len, systems))
        or len(train) != report["train_rows"]
        or len(valid) != report["validation"][0]["n"]
        or len(systems[0]) != report["train_systems"]
        or len(systems[2]) != report["test_systems"]
    ):
        raise ValueError("System overlap or incorrect partition size")
    with (folder / "test.csv").open(newline="") as f:
        reference = list(csv.DictReader(f))
    for (mid, _, label, system), r in zip(test, reference, strict=True):
        if (mid, label, system) != (r["id"], int(r["target"]), r["system"]):
            raise ValueError("Changed test membership")
    return report, (train, valid, test), reference


def control(train, test):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), lowercase=False)
    model = LogisticRegression(max_iter=500)
    model.fit(vec.fit_transform(r[1] for r in train), [r[2] for r in train])
    return model.decision_function(vec.transform(r[1] for r in test)).tolist()


def neural(root, size, report, groups):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    print(
        json.dumps(dict(torch=str(torch.__version__), cpu=torch.backends.cpu.get_cpu_capability())),
        flush=True,
    )
    if size == "0.5B":
        from research.score import load

        model = load(root / "base-small", size)
        titles = [row[1] for row in groups[-1]]
        with model.model.disable_adapter():
            base = model.scores(titles, report["batch"])
        return base, model.scores(titles, report["batch"])

    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from research.cache_lm import Cached
    from research.tests.check_topic_replay import keep_batches

    depth = len(
        json.loads((HOME / size / "adapter_config.json").read_bytes())["layers_to_transform"]
    )
    model = Cached(root / "base-medium", size, depth)
    if model.start != report["cached_layers"]:
        raise ValueError("Different layer configuration")
    rows = [row for part in groups for row in part]
    n = len(groups[-1])
    lengths = [len(model.tokenizer.encode(row[1], add_special_tokens=False)) for row in rows]
    keep = keep_batches(lengths, len(rows) - n, report["batch"])
    if keep[-n:] != list(range(len(rows) - n, len(rows))):
        raise ValueError("Incorrect test alignment")
    indices = range(len(keep) - n, len(keep))
    with tempfile.TemporaryDirectory() as folder:
        model.cache([rows[i] for i in keep], Path(folder), report["batch"])
        model.adapter()
        with model.peft.disable_adapter():
            base = model.score(indices, report["micro"])
        state = load_file(HOME / size / "adapter_model.safetensors")
        set_peft_model_state_dict(model.peft, state)
        tuned = model.score(indices, report["micro"])
        del model.state
        return base, tuned


def compare(reference, key, values):
    from sklearn.metrics import average_precision_score, roc_auc_score

    old = [float(r[key]) for r in reference]
    labels = [int(r["target"]) for r in reference]
    errors = [abs(a - b) for a, b in zip(old, values, strict=True)]
    if not errors or any(not math.isfinite(e) for e in errors):
        raise ValueError("Missing or nonfinite scores")
    budget = max(1, len(labels) // 10)

    def top(scores):
        # Keep the archived test order for ties, matching gap_lm.metrics.
        return set(sorted(range(len(labels)), key=lambda i: -scores[i])[:budget])

    before, after = top(old), top(values)
    return dict(
        predictor=key,
        cases=len(labels),
        max_absolute_error=max(errors),
        outside_tolerance=sum(e > TOLERANCE for e in errors),
        ap=float(average_precision_score(labels, values)),
        roc_auc=float(roc_auc_score(labels, values)),
        budget=budget,
        selected_overlap=len(before & after),
        archived_hits=sum(labels[i] for i in before),
        replay_hits=sum(labels[i] for i in after),
    )


def run(root, size, inputs_only=False, control_only=False):
    report, groups, reference = inputs(root, size)
    print(
        json.dumps(
            dict(
                size=size, splits=list(map(len, groups)), test_positive=sum(r[2] for r in groups[2])
            )
        ),
        flush=True,
    )
    if inputs_only:
        return
    predictions = {"ngram": control(groups[0], groups[-1])}
    if not control_only:
        predictions["base"], predictions["lora"] = neural(root, size, report, groups)
    drift = []
    for key, values in predictions.items():
        result = compare(reference, key, values)
        print(json.dumps(result), flush=True)
        if result["outside_tolerance"] or result["selected_overlap"] != result["budget"]:
            drift.append(key)
    if drift:
        raise AssertionError(f"Screening replay differs for {drift}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("size", choices=list(MODELS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true")
    mode.add_argument("--control-only", action="store_true")
    args = parser.parse_args()
    run(args.root, args.size, args.inputs_only, args.control_only)

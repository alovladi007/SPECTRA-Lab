"""Replay the two archived PBE screening experiments without refitting an adapter.

The default runs the original base, adapter and character n-gram control.
Use --inputs-only with just the restored database, or --control-only for
the character baseline without loading any neural weights.
Use --report FILE to retain material ranks and selection changes even on drift.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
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


def ranked(scores):
    # Python's stable sort preserves test order at ties, as in gap_lm.metrics.
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def ranking_details(reference, key, values, budget):
    """Track shortlist substitutions at every prefix in one pass over both orders."""
    old = [float(row[key]) for row in reference]
    n = len(old)
    if not 1 <= budget <= n or len(values) != n:
        raise ValueError("Invalid selection budget or score count")
    labels = [int(row["target"]) for row in reference]
    before, after = ranked(old), ranked(values)
    old_rank, new_rank = [0] * n, [0] * n
    original_hits = replay_hits = common = 0
    curve = []
    for k, (a, b) in enumerate(zip(before, after, strict=True), 1):
        # An ID enters the intersection once, when its second rank becomes known.
        old_rank[a] = k
        common += int(new_rank[a] != 0)
        new_rank[b] = k
        common += int(old_rank[b] != 0)
        original_hits += labels[a]
        replay_hits += labels[b]
        if k != common:
            curve.append(
                dict(budget=k, replacements=k - common, hit_change=replay_hits - original_hits)
            )
    records = []
    for i, row in enumerate(reference):
        was_in, now_in = old_rank[i] <= budget, new_rank[i] <= budget
        records.append(
            dict(
                id=row["id"],
                system=row["system"],
                target=labels[i],
                archived_score=old[i],
                replay_score=float(values[i]),
                archived_rank=old_rank[i],
                replay_rank=new_rank[i],
                selection="unchanged" if was_in == now_in else ("entered" if now_in else "left"),
            )
        )
    return dict(changed_budgets=curve, records=records)


def compare(reference, key, values):
    from sklearn.metrics import average_precision_score, roc_auc_score

    old = [float(r[key]) for r in reference]
    labels = [int(r["target"]) for r in reference]
    errors = [abs(a - b) for a, b in zip(old, values, strict=True)]
    if not errors or any(not math.isfinite(e) for e in errors):
        raise ValueError("Missing or nonfinite scores")
    budget = max(1, len(labels) // 10)

    before, after = set(ranked(old)[:budget]), set(ranked(values)[:budget])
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


def processor():
    """Record the processor model when available, without the host name."""
    try:
        with Path("/proc/cpuinfo").open(errors="replace") as stream:
            for line in stream:
                field, _, value = line.partition(":")
                if field.strip() == "model name" and value.strip():
                    return value.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def run(root, size, inputs_only=False, control_only=False, output=None):
    if output is not None:
        if inputs_only:
            raise ValueError("A report requires replayed scores")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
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
    drift, details = [], {}
    for key, values in predictions.items():
        result = compare(reference, key, values)
        print(json.dumps(result), flush=True)
        if output is not None:
            details[key] = dict(
                summary=result,
                **ranking_details(reference, key, values, result["budget"]),
            )
        if result["outside_tolerance"] or result["selected_overlap"] != result["budget"]:
            drift.append(key)
    if output is not None:
        import sklearn

        runtime = dict(
            python=platform.python_version(),
            machine=platform.machine(),
            processor=processor(),
            sklearn=sklearn.__version__,
        )
        if not control_only:
            import torch

            gpu = size == "0.5B" and torch.cuda.is_available()
            runtime.update(
                torch=str(torch.__version__),
                cpu_capability=torch.backends.cpu.get_cpu_capability(),
                onednn_max_cpu_isa=os.getenv("ONEDNN_MAX_CPU_ISA"),
                threads=torch.get_num_threads(),
                device=torch.cuda.get_device_name() if gpu else "cpu",
            )
        audit = dict(
            version=1,
            size=size,
            test_sha256=report["test_sha256"],
            weights_sha256=None if control_only else report["weights_sha256"],
            adapter_sha256=None if control_only else report["adapter_sha256"],
            tolerance=TOLERANCE,
            runtime=runtime,
            failed_predictors=drift,
            predictors=details,
        )
        payload = json.dumps(audit, allow_nan=False)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    if drift:
        raise AssertionError(f"Screening replay differs for {drift}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("size", choices=list(MODELS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true")
    mode.add_argument("--control-only", action="store_true")
    parser.add_argument("--report", type=Path, help="Write a new JSON file with per-record ranks")
    args = parser.parse_args()
    if args.inputs_only and args.report:
        parser.error("--report requires replayed scores, remove --inputs-only")
    run(args.root, args.size, args.inputs_only, args.control_only, args.report)

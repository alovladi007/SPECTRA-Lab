"""Replay archived title probabilities without training or replacing predictions.

Run from the repository root with the restored medium checkpoint. The three
inference paths must agree on 12 fixed examples. Rebuild every held-out score
with the original length buckets, keeping the neighbors from the other splits
when a frozen prefix batch crosses a split boundary.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gc
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from research.classify_titles import check, compact, direct, stream
from research.topic_parity import prefixes
from research.topics import cohort, LETTERS, OUT, prompt

TOLERANCE = 1e-5


def keep_batches(lengths, start, width=12):
    """Keep complete prefix batches intersecting the held-out suffix."""
    if not 0 <= start < len(lengths) or width < 1:
        raise ValueError("Invalid test range or prefix batch size")
    by_length = defaultdict(list)
    for i, size in enumerate(lengths):
        by_length[size].append(i)
    selected = []
    for indices in by_length.values():
        for i in range(0, len(indices), width):
            batch = indices[i : i + width]
            if batch[-1] >= start:
                selected.extend(batch)
    return sorted(selected)


def compare_scores(actual, expected, labels):
    """Report numerical, ranking and classification changes separately."""
    if actual.shape != expected.shape or expected.shape != (len(labels), len(LETTERS)):
        raise ValueError("Unexpected score dimensions")
    if not len(labels) or np.any((labels < 0) | (labels >= len(LETTERS))):
        raise ValueError("Unexpected retrieval labels")
    for values in (actual, expected):
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Invalid title probabilities")
        np.testing.assert_allclose(values.sum(1), 1, rtol=0, atol=TOLERANCE)
    errors = np.abs(actual - expected)
    rank = np.argsort(-actual, axis=1, kind="stable")
    old = np.argsort(-expected, axis=1, kind="stable")
    return dict(
        titles=len(labels),
        scores=int(actual.size),
        max_absolute_error=float(errors.max()),
        mean_absolute_error=float(errors.mean()),
        changed_labels=int((old[:, 0] != rank[:, 0]).sum()),
        changed_top_three_sets=int(
            np.any(np.sort(rank[:, :3]) != np.sort(old[:, :3]), axis=1).sum()
        ),
        outside_tolerance=int((errors > TOLERANCE).sum()),
        correct=int((rank[:, 0] == labels).sum()),
        top_three_correct=int((rank[:, :3] == labels[:, None]).any(axis=1).sum()),
    )


def replay(base, parts):
    import torch
    from safetensors.torch import load_file
    from research.cpu_qwen import Compact

    model = Compact(base, LETTERS)
    model.load(load_file(OUT / "adapter_model.safetensors"))
    rows = [
        (doi, prompt(model.tokenizer, title), label, year)
        for group in parts
        for doi, title, label, year in group
    ]
    first = len(rows) - len(parts[-1])
    keep = keep_batches([len(model.tokenizer.encode(r[1])) for r in rows], first)
    offset = len(keep) - len(parts[-1])
    if keep[offset:] != list(range(first, len(rows))):
        raise ValueError("Changed cohort order")

    def predict(width):
        scores = {}
        for batch in model.batches(range(offset, len(keep)), width):
            values = model.logits(batch).softmax(-1).numpy()
            scores.update(zip(batch, values, strict=True))
        return np.stack([scores[i] for i in range(offset, len(keep))])

    with TemporaryDirectory() as folder, torch.no_grad():
        model.cache([rows[i] for i in keep], Path(folder))
        try:
            return predict(6), predict(1)
        finally:
            del model.state


def run(base):
    import torch
    from research.cpu_qwen import LocalTokens

    torch.set_num_threads(2)
    report = check(base)
    fields, parts = cohort()
    if fields != report["fields"] or report["implementation"] != "cpu_qwen":
        raise ValueError("Changed title model or fields")
    with (OUT / "predictions.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    test = parts[-1]
    if len(test) != 720 or any(
        (row["doi"], int(row["label"]), int(row["year"])) != (doi, k, year)
        for row, (doi, _, k, year) in zip(records, test, strict=True)
    ):
        raise ValueError("Unexpected title cohort")
    chosen = [next(i for i, row in enumerate(test) if row[2] == k) for k in range(len(fields))]
    titles = [test[i][1] for i in chosen]
    labels = np.array([row[2] for row in test])
    expected = np.array([[float(row["score_" + name]) for name in fields] for row in records])
    details = dict(
        torch=str(torch.__version__),
        machine=platform.machine(),
        cpu=torch.backends.cpu.get_cpu_capability(),
        threads=torch.get_num_threads(),
        absolute_tolerance=TOLERANCE,
        prefixes=prefixes(LocalTokens(base), parts),
        weights=report["weights_sha256"],
        adapter=report["hashes"]["adapter_model.safetensors"],
        predictions=report["hashes"]["predictions.csv"],
    )
    print(json.dumps(details), flush=True)
    failed = []

    def record(name, actual, reference, targets):
        result = compare_scores(actual, reference, targets)
        print(json.dumps({"comparison": name, **result}), flush=True)
        if result["outside_tolerance"] or result["changed_labels"]:
            failed.append(name)

    standard = direct(base, titles)
    record("direct vs archive", standard, expected[chosen], labels[chosen])
    for backend in (compact, stream):
        gc.collect()
        values = backend(base, titles)
        record(backend.__name__ + " vs direct", values, standard, labels[chosen])
        record(backend.__name__ + " vs archive", values, expected[chosen], labels[chosen])
    gc.collect()
    batches, singles = replay(base, parts)
    record("original batches vs archive", batches, expected, labels)
    record("single head vs original batches", singles, batches, labels)
    record("single head vs archive", singles, expected, labels)
    record("direct vs original batches", standard, batches[chosen], labels[chosen])
    if failed:
        raise AssertionError("Replay drift in " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)

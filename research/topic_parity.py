"""Audit truncated title collisions and check alternate inference paths.

Read the release's per-DOI probability vectors as independent fixtures. Select
the first held-out paper per field, in the stored shuffled order, irrespective
of prediction quality.
"""

from __future__ import annotations
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import numpy as np
from research.classify_titles import check, stream, compact, direct
from research.topics import OUT, cohort, key, prompt


def prefixes(tokenizer, parts):
    groups = [[key(prompt(tokenizer, row[1])) for row in group] for group in parts]
    train, validation, test = groups
    counts = Counter(item for g in groups for item in g)
    return dict(
        distinct=[len(set(g)) for g in groups],
        train_validation=len(set(train) & set(validation)),
        train_test=len(set(train) & set(test)),
        validation_test=len(set(validation) & set(test)),
        test_repeated=sum(counts[v] > 1 for v in test),
    )


def run(base, backend):
    import torch
    from research.cpu_qwen import LocalTokens

    torch.set_num_threads(2)
    report = check(base)
    fields, parts = cohort()
    if report["fields"] != fields:
        raise ValueError("Title labels differ")
    tok = LocalTokens(base)
    info = prefixes(tok, parts)
    print("Normalized prefix overlap", info, flush=True)
    with (OUT / "predictions.csv").open() as f:
        records = list(csv.DictReader(f))
    test = parts[2]
    if [r[0] for r in test] != [r["doi"] for r in records]:
        raise ValueError("Cohort order differs")
    chosen = [next(i for i, x in enumerate(test) if x[2] == k) for k in range(len(fields))]
    titles = [test[i][1] for i in chosen]
    expected = np.array([[float(records[i]["score_" + k]) for k in fields] for i in chosen])
    method = {"compact": compact, "direct": direct, "stream": stream}[backend]
    y = method(base, titles)
    diff = float(np.max(abs(expected - y)))
    output = dict(
        prefixes=info,
        backend=backend,
        cases=len(y),
        max_absolute_difference=diff,
        matching_labels=int(np.sum(y.argmax(1) == expected.argmax(1))),
    )
    print(json.dumps(output), flush=True)
    np.testing.assert_allclose(y, expected, atol=1e-5, rtol=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("--backend", choices=["direct", "stream", "compact"], default="direct")
    a = p.parse_args()
    run(a.base, a.backend)

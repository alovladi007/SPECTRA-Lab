"""Recompute individual evidence answers from the actual printed values.

The task inputs are streamed from the Git archive using the normal dataset
reader. Decimal arithmetic on the prompt is independent of the float-based
source labels. Writing each prompt or answer to disk is unnecessary.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

from research.alexandria import digest
from research.evidence_checks import match
from research.restore_assets import MANIFEST
from research.sources import ATLAS
from services.analysis.app.ml.rlhf.atlas_pairs import AtlasPairs, TASKS, grade

LIMIT = re.compile(r"at most (10|25|50|100) meV/atom")
GAP = Decimal("0.5")
HULL = Decimal("0.05")


def read(prompt):
    question, raw = prompt.split("\n")
    row = json.loads(raw, parse_float=Decimal)
    gap, direct, hull = row["gap_eV"], row["direct_eV"], row["hull_eV_per_atom"]
    if "both gap >= 0.5 eV and energy above hull <= 0.05 eV/atom?" in question:
        task = "joint_screen"
        answer = None if None in (gap, hull) else gap >= GAP and hull <= HULL
    elif "direct gap at least the fundamental gap" in question:
        task = "gap_order"
        answer = None if None in (gap, direct) else direct >= gap
    elif match := LIMIT.search(question):
        task = "hull_limit"
        answer = None if hull is None else hull * 1000 <= int(match[1])
    else:
        raise ValueError("Unknown evidence question")
    label = "unknown" if answer is None else "yes" if answer else "no"
    return task, row["id"], label


def replay(rows, reference):
    split = rows.category
    counts = {task: Counter(yes=0, no=0, unknown=0) for task in TASKS}
    signature = hashlib.sha256()
    for i in range(len(rows)):
        if i % 250000 == 0:
            print(split, i, "of", len(rows), flush=True)
        item = rows[i]
        task, mid, label = read(item["prompt"])
        if (
            task != item["task"]
            or item["split"] != split
            or mid != item["source"]["id"]
            or grade(item, json.dumps({"id": mid, "decision": label})) != "correct"
        ):
            raise ValueError(f"Label, source or partition mismatch at {split} row {i}")
        counts[task][label] += 1
        signature.update(item["prompt"].encode() + b"\0")
    if counts != reference["counts"][split] or len(rows) != reference["partitions"][split]["n"]:
        raise ValueError("Different task totals")
    majority = sum(counts[t][label] for t, label in reference["majority"].items())
    if majority != reference["baseline_correct"][split]:
        raise ValueError("Different label-only control")
    return dict(
        split=split,
        verified=len(rows),
        prompt_sha256=signature.hexdigest(),
        baseline_correct=majority,
        counts=counts,
    )


def run(database, index, splits):
    reference = json.loads((ATLAS / "instructions.json").read_bytes())
    archived = {r["name"]: r["sha256"] for r in json.loads(MANIFEST.read_bytes())["files"]}
    manifest = index / "manifest.json"
    if digest(manifest) != archived["indexes/atlas-index/manifest.json"] or json.loads(
        manifest.read_bytes()
    ) != {
        k: reference[k] for k in ("format", "release", "database_sha256", "partitions", "examples")
    }:
        raise ValueError("Unexpected individual dataset manifest")
    if digest(database) != reference["database_sha256"]:
        raise ValueError("Different database release")
    for split in splits:
        if digest(index / (split + ".u32")) != archived["indexes/atlas-index/" + split + ".u32"]:
            raise ValueError("Unexpected offsets for " + split)
        with closing(AtlasPairs(database, index, split, verified=True)) as rows:
            result = replay(rows, reference)
        match("individual", result)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("--split", choices=["test", "validation", "train"])
    args = parser.parse_args()
    run(args.database, args.index, [args.split] if args.split else ["test", "validation", "train"])

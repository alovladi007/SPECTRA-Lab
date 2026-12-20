"""Verify every paired evidence prompt against the restored database.

Use the production dataset reader and the independent decimal-unit comparator.
No prompts or labels are written to disk. The stored control uses unconverted
digits to expose how often an incorrect method can pass these examples.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path

from research.alexandria import digest
from research.compare_units import evaluate
from research.restore_assets import MANIFEST
from research.sources import ATLAS
from services.analysis.app.ml.rlhf.contrast import Contrasts


class Progress:
    def __init__(self, records):
        self.records = records
        self.category = records.category

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index % 150000 == 0:
            print(self.category, index, "of", len(self), flush=True)
        result = self.records[index]
        if result["split"] != self.category or result["view"] != index % 3:
            raise ValueError(f"Incorrect split or view at {index}")
        return result


def reconcile(result, release):
    split = result["split"]
    partition = release["partitions"][split]
    groups = partition["groups"]
    if (
        result["groups"] != groups
        or result["n"] != partition["examples"]
        or result["verified"] != 3 * groups
        or result["masked_correct"] != groups
        or result["complete"] != result["reversed_correct"]
        or result["correct"] + sum(result["errors"].values()) != result["n"]
        or {task: row["n"] for task, row in result["fields"].items()}
        != {k: 3 * v for k, v in partition["properties"].items()}
    ):
        raise ValueError(f"Incomplete comparison coverage in {split}")
    if split == "test" and result != release["control"]:
        raise ValueError("Test prompt order or grading differs from the release")


def run(database, index, splits):
    release = json.loads((ATLAS / "contrast.json").read_bytes())
    inventory = json.loads(MANIFEST.read_bytes())
    archived = {item["name"]: item["sha256"] for item in inventory["files"]}
    manifest = index / "manifest.json"
    if digest(manifest) != archived["indexes/contrast-index/manifest.json"] or json.loads(
        manifest.read_bytes()
    ) != {k: v for k, v in release.items() if k != "control"}:
        raise ValueError("Unexpected paired dataset manifest")
    if digest(database) != release["database_sha256"]:
        raise ValueError("Unexpected database")
    for split in splits:
        if digest(index / (split + ".u32")) != archived["indexes/contrast-index/" + split + ".u32"]:
            raise ValueError("Unexpected offsets for " + split)
        with closing(Contrasts(database, index, split, verified=True)) as rows:
            result = evaluate(Progress(rows))
        reconcile(result, release)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("--split", choices=["test", "validation", "train"])
    args = parser.parse_args()
    run(args.database, args.index, [args.split] if args.split else ["test", "validation", "train"])

"""Match generated evidence questions to the original, ordered prompt streams."""

import json
from pathlib import Path
import re


REFERENCE = Path(__file__).with_name("evidence_replay.json")
SPLITS = {"train", "validation", "test"}


def match(kind, result):
    split = result["split"]
    reference = json.loads(REFERENCE.read_bytes())
    if result != reference[kind][split]:
        raise ValueError(f"Different {kind} evidence prompts or outcomes for {split}")


def check_results(data, individual, paired):
    if (
        set(data) != {"database_sha256", "individual", "paired"}
        or data["database_sha256"] != individual["database_sha256"]
        or data["database_sha256"] != paired["database_sha256"]
        or set(data["individual"]) != SPLITS
        or set(data["paired"]) != SPLITS
    ):
        raise ValueError("Incomplete evidence replay or different database")
    hashes = set()
    for split in sorted(SPLITS):
        one = data["individual"][split]
        two = data["paired"][split]
        for row in (one, two):
            sha = row["prompt_sha256"]
            if row["split"] != split or not re.fullmatch("[0-9a-f]{64}", sha) or sha in hashes:
                raise ValueError(f"Wrong or repeated prompt fingerprint in {split}")
            hashes.add(sha)
        if (
            one["verified"] != individual["partitions"][split]["n"]
            or one["counts"] != individual["counts"][split]
            or one["baseline_correct"] != individual["baseline_correct"][split]
        ):
            raise ValueError(f"Different individual control in {split}")
        reconcile(two, paired)


def reconcile(two, paired):
    split = two["split"]
    partition = paired["partitions"][split]
    if (
        two["groups"] != partition["groups"]
        or two["verified"] != partition["examples"]
        or two["verified"] != two["n"]
        or two["complete"] != two["reversed_correct"]
        or two["masked_correct"] != two["groups"]
        or two["method"] != paired["control"]["method"]
        or {task: r["n"] for task, r in two["fields"].items()}
        != {k: 3 * v for k, v in partition["properties"].items()}
        or any(not 0 <= r["correct"] <= r["n"] for r in two["fields"].values())
        or two["correct"] != sum(r["correct"] for r in two["fields"].values())
        or two["correct"] + sum(two["errors"].values()) != two["n"]
        or not 0 <= two["complete"] <= two["groups"]
    ):
        raise ValueError(f"Incomplete comparison coverage in {split}")
    if split == "test" and two != paired["control"]:
        raise ValueError("Test prompt order or grading differs from the release")


def verify(individual, paired):
    check_results(json.loads(REFERENCE.read_bytes()), individual, paired)

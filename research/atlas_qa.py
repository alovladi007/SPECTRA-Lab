"""Audit evidence tasks with exact tallies and controls that ignore the evidence."""

import argparse
import json
from pathlib import Path
from collections import Counter
from contextlib import closing
from services.analysis.app.ml.rlhf.atlas_pairs import (
    DATABASE_SHA256,
    SPLITS,
    TASKS,
    db,
    sha,
    split,
    task_for,
    grade,
    example,
    SELECT,
    RID,
)
from research.sources import ATLAS

LABELS = ("yes", "no", "unknown")


def audit(database, index, *, expected=DATABASE_SHA256):
    """Compare index membership and task counts to an independent sequential pass."""
    manifest = json.loads((index / "manifest.json").read_text())
    if sha(database) != expected or manifest["database_sha256"] != expected:
        raise ValueError("Database mismatch")
    counts = {s: {t: Counter({label: 0 for label in LABELS}) for t in TASKS} for s in SPLITS}
    from contextlib import ExitStack

    with closing(db(database)) as conn, ExitStack() as stack:
        files = {}
        for s in SPLITS:
            path = index / (s + ".u32")
            if sha(path) != manifest["partitions"][s]["sha256"]:
                raise ValueError("Index hash mismatch")
            files[s] = stack.enter_context(path.open("rb"))
        query = """SELECT rowid,system,shard,ordinal,
          CASE WHEN gap IS NULL OR hull IS NULL THEN NULL ELSE gap>=0.5 AND hull<=0.05 END,
          direct>=gap,
          hull <= (CASE (ordinal+shard)%4 WHEN 0 THEN 0.010 WHEN 1 THEN 0.025
                  WHEN 2 THEN 0.050 ELSE 0.100 END)
          FROM material ORDER BY rowid"""
        for i, system, shard, ordinal, *tests in conn.execute(query):
            s = split(system)
            if files[s].read(4) != RID.pack(i):
                raise ValueError("Split membership disagrees")
            task = task_for(shard, ordinal)
            val = tests[TASKS.index(task)]
            label = "unknown" if val is None else "yes" if val else "no"
            counts[s][task][label] += 1
            if i % 8191 == 1:
                item = example(conn.execute(SELECT, (i,)).fetchone())
                if item["task"] != task or json.loads(item["response"])["decision"] != label:
                    raise ValueError("SQL control disagrees")
        if any(f.read(1) for f in files.values()):
            raise ValueError("Unexpected rows")
    for s in SPLITS:
        for t in TASKS:
            if sum(counts[s][t].values()) != manifest["partitions"][s]["tasks"].get(t, 0):
                raise ValueError("Task count mismatch")
    for ex in manifest["examples"]:
        if grade(ex, ex["response"]) != "correct":
            raise ValueError("Invalid example")
    decisions = {t: max(LABELS, key=counts["train"][t].get) for t in TASKS}
    manifest.update(
        counts=counts,
        majority=decisions,
        baseline_correct={s: sum(counts[s][t][decisions[t]] for t in TASKS) for s in SPLITS},
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    result = audit(args.database, args.index)
    (ATLAS / "instructions.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["counts"]["test"], result["baseline_correct"])

"""Stream, grade or audit a unit-reading challenge without external services.

Score one raw JSON answer per line, in exported order. Keep prompts and reports
separate. Evaluation uses a fresh reference pass over the pinned index.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from services.analysis.app.ml.rlhf.atlas_pairs import grade
from services.analysis.app.ml.rlhf.contrast import Contrasts
from research.sources import ATLAS


def parse(item, *, convert=True):
    """Independent comparator seeing only the two values printed on the last prompt line."""
    left, right = json.loads(item["prompt"].splitlines()[-1])
    if left["value"] is None or right["value"] is None:
        result = "unknown"
    else:

        def number(x):
            scale = Decimal("0.001") if convert and x["unit"].startswith("meV") else Decimal(1)
            return Decimal(x["value"]) * scale

        result = "yes" if number(left) > number(right) else "no"
    return json.dumps({"id": left["id"], "decision": result}, separators=(",", ":"))


def sequence(rows):
    for start in range(0, len(rows), 3):
        group = [rows[i] for i in range(start, start + 3)]
        if {json.loads(case["response"])["decision"] for case in group} != {"yes", "no", "unknown"}:
            raise ValueError("Unbalanced trio")
        # Vary presentation so, for example, the first case is not always the original order.
        yield sorted(group, key=lambda row: hashlib.sha256(row["prompt"].encode()).digest())


def export(rows, stream):
    for group in sequence(rows):
        for case in group:
            stream.write(json.dumps({"prompt": case["prompt"]}, ensure_ascii=False) + "\n")


def evaluate(rows, answers=None):
    errors = Counter()
    correct = Counter()
    counts = Counter()
    groups = Counter()
    signature = hashlib.sha256()
    verified = 0
    for group in sequence(rows):
        good = []
        task = group[0]["task"]
        for case in group:
            signature.update(case["prompt"].encode() + b"\0")
            if answers is None:
                if grade(case, parse(case)) != "correct":
                    raise ValueError("Unit conversion disagrees with source ordering")
                verified += 1
                answer = parse(case, convert=False)
            else:
                answer = answers.readline(4097)
                if not answer or len(answer) > 4096:
                    raise ValueError("Missing or oversized output")
            status = grade(case, answer)
            if status != "correct":
                errors[status] += 1
            else:
                good.append(case["view"])
            counts[task] += 1
            correct[task] += int(status == "correct")
        groups["all"] += int(len(good) == 3)
        groups["reversal"] += int(0 in good and 1 in good)
        groups["withheld"] += int(2 in good)
    if answers is not None and answers.read(1):
        raise ValueError("More predictions than prompts")
    return dict(
        split=rows.category,
        method="raw digits without conversion" if answers is None else "supplied answers",
        prompt_sha256=signature.hexdigest(),
        groups=len(rows) // 3,
        complete=groups["all"],
        reversed_correct=groups["reversal"],
        masked_correct=groups["withheld"],
        n=len(rows),
        correct=sum(correct.values()),
        errors=dict(errors),
        verified=verified,
        fields={k: dict(n=v, correct=correct[k]) for k, v in counts.items()},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("database", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--limit", type=int, help="Number of complete trios")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, help="Create prompt-only JSONL")
    mode.add_argument("--answers", type=Path, help="Raw answers, one line per prompt")
    mode.add_argument("--release", action="store_true")
    args = p.parse_args()
    with closing(Contrasts(args.database, args.index, args.split, limit=args.limit)) as rows:
        if args.export:
            with args.export.open("x", encoding="utf-8") as out:
                export(rows, out)
            return
        if args.answers:
            with args.answers.open("rt", encoding="utf-8") as inp:
                result = evaluate(rows, inp)
        else:
            result = evaluate(rows)
        if args.release:
            if args.split != "test" or args.limit is not None:
                p.error("Release requires the complete test partition")
            manifest = json.loads((args.index / "manifest.json").read_bytes())
            manifest["control"] = result
            (ATLAS / "contrast.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

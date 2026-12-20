"""Link each held-out decision to its original DOI and independently recompute metrics."""

import csv
import json
import math
from pathlib import Path

from research.alexandria import digest
from research.sources import ATLAS

MODEL = Path(__file__).resolve().parent / "models/topics"


def decisions(report):
    data = json.loads((ATLAS / "publications.json").read_bytes())
    if (
        report["publication_sha256"] != digest(ATLAS / "publications.json")
        or data["sections"] != report["fields"]
    ):
        raise ValueError("Unexpected title catalog")
    for name in ["adapter_config.json", "adapter_model.safetensors", "predictions.csv"]:
        if digest(MODEL / name) != report["hashes"][name]:
            raise ValueError(name)
    pos = {row[0]: i for i, row in enumerate(data["records"])}
    trace = []
    n = len(data["sections"])
    seen = set()
    counts = {k: [[0] * n for _ in range(n)] for k in ["adapter", "linear"]}
    with (MODEL / "predictions.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            index = pos[record["doi"]]
            source = data["records"][index]
            true = int(record["label"])
            if (
                not 0 <= true < n
                or index in seen
                or not 2023 <= source[2] <= 2026
                or int(record["year"]) != source[2]
                or source[5] != [data["sections"][true]]
            ):
                raise ValueError("Wrong or duplicate label")
            seen.add(index)
            scores = [float(record["score_" + area]) for area in data["sections"]]
            if any(not (0 <= v <= 1) for v in scores) or abs(sum(scores) - 1) > 1.0e-5:
                raise ValueError("Invalid score")
            choices = sorted(range(n), key=lambda i: -scores[i])[:3]
            alt = int(record["control"])
            if choices[0] != int(record["prediction"]) or not 0 <= alt < n:
                raise ValueError("Incorrect prediction")
            counts["adapter"][true][choices[0]] += 1
            counts["linear"][true][alt] += 1
            trace.append([index, true, alt, choices, [round(scores[j], 6) for j in choices]])
    if len(trace) != report["test"] or any(sum(row) != 60 for row in counts["adapter"]):
        raise ValueError("Wrong sample size")
    for name, matrix in counts.items():
        stats = report[name]
        correct = sum(row[i] for i, row in enumerate(matrix))
        f1 = (
            sum(2 * row[i] / (sum(row) + sum(v[i] for v in matrix)) for i, row in enumerate(matrix))
            / n
        )
        if (
            stats["confusion"] != matrix
            or stats["correct"] != correct
            or not math.isclose(stats["macro_f1"], f1)
            or not math.isclose(stats["accuracy"], correct / len(trace))
        ):
            raise ValueError("Metrics disagree")
    if not math.isclose(
        report["adapter"]["top3"], sum(row[1] in row[3] for row in trace) / len(trace)
    ):
        raise ValueError("Ranking mismatch")
    return trace


def check_router(report, model):
    """Check portable weights, cohort identity and aggregate counters offline."""
    from base64 import b64decode

    fields, terms = model["fields"], model["terms"]
    labels = {i: t for i, t, *_ in report["decisions"]}
    n = len(labels)
    stress = model["stress"]
    if (
        model["source_sha256"] != report["publication_sha256"]
        or fields != report["fields"]
        or len(set(terms)) != len(terms)
        or len(model["idf"]) != len(terms)
        or len(model["bias"]) != len(fields)
        or len(b64decode(model["weights"], validate=True)) != len(terms) * len(fields)
        or not 0 < model["temperature"] <= 3
        or not 0 < model["scale"] < 1
        or model["train"] != report["train"]
        or model["validation"]["n"] != report["validation"]
        or model["test"]["n"] != n
        or len(stress["control"]) != 128
        or not all(0 <= c <= n for c in stress["control"])
        or len(stress["masked"]) != n
    ):
        raise ValueError("Invalid title classifier export")
    hits = masked = 0
    for row, alt in zip(model["decisions"], stress["masked"], strict=True):
        i, t, p, score, known = row
        if labels.pop(i, None) != t or not (
            0 <= p < len(fields) and -1 <= alt < len(fields) and 0 <= score <= 1 and known >= 0
        ):
            raise ValueError("Invalid title decision")
        hits += t == p
        masked += t == alt
    if (
        labels
        or hits != model["test"]["correct"]
        or masked != stress["correct"]
        or stress["empty"] != stress["masked"].count(-1)
    ):
        raise ValueError("Title decision totals differ")


if __name__ == "__main__":
    p = ATLAS / "topics.json"
    report = json.loads(p.read_bytes())
    report["decisions"] = decisions(report)
    p.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")

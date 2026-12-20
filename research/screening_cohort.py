"""Join published Qwen screening scores to their verified first-shard PBE inputs."""

import argparse
import csv
import json
import math
from pathlib import Path

from research.alexandria import digest, MANIFEST
from research.pbe_projections import first_shard
from research.screening_data import fold
from research.sources import ATLAS

HOME = Path(__file__).resolve().parent
OUT = ATLAS / "screening.json"
SIZES = ("0.5B", "1.5B")
METHODS = ("lora", "ngram", "base")


def predictions():
    rows = {}
    files = {}
    for i, size in enumerate(SIZES):
        folder = HOME / "models" / size
        report = json.loads((folder / "metrics.json").read_bytes())
        path = folder / "test.csv"
        files[size] = digest(path)
        if files[size] != report["test_sha256"]:
            raise ValueError("Wrong held-out test file")
        with path.open(newline="") as f:
            records = list(csv.DictReader(f))
        if len(records) != 2048 or len({r["id"] for r in records}) != len(records):
            raise ValueError("Repeated or missing screening examples")
        if i and list(rows) != [r["id"] for r in records]:
            raise ValueError("Mismatched screening order")
        for r in records:
            mid = r["id"]
            target = int(r["target"])
            if target not in (0, 1) or fold(r["system"]) != 0:
                raise ValueError("Wrong screening partition or target")
            current = rows.setdefault(
                mid, dict(id=mid, system=r["system"], target=target, scores=[])
            )
            if current["system"] != r["system"] or current["target"] != target:
                raise ValueError(f"Unpaired test record {mid}")
            values = [float(r[key]) for key in METHODS]
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Invalid scores {mid}")
            current["scores"].extend(values)
    return dict(
        test_sha256=files,
        methods=[f"{size} {key}" for size in SIZES for key in METHODS],
        projection=json.loads(MANIFEST.read_bytes())[0]["projection"],
        rows=list(rows.values()),
    )


def build(database):
    data = predictions()
    needed = {r["id"]: r for r in data["rows"]}

    def add(row):
        r = needed.pop(row[0], None)
        if r is None:
            return
        if r["system"] != row[3] or row[6] is None or r["target"] != int(row[6] >= 0.5):
            raise ValueError(f"Different source label or system for {row[0]}")
        r.update(formula=row[1], composition=row[2], sg=row[4], gap=row[6], ordinal=row[-1])

    if first_shard(database, add) != data["projection"] or needed:
        raise ValueError("Screening cohort does not match the first shard")
    return data


def check(data, database=None):
    if database is not None:
        if data != build(database):
            raise ValueError("Screening measurements differ from the database")
        return
    expected = predictions()
    if {**data, "rows": []} != {**expected, "rows": []}:
        raise ValueError("Mismatched screening identity")
    for row, ref in zip(data["rows"], expected["rows"], strict=True):
        if (
            any(row[k] != v for k, v in ref.items())
            or not row["formula"]
            or not row["composition"]
            or not 1 <= row["sg"] <= 230
            or not math.isfinite(row["gap"])
            or int(row["gap"] >= 0.5) != ref["target"]
            or not 0 <= row["ordinal"] < 100000
        ):
            raise ValueError(f"Mismatched screening prediction {ref['id']}")
    if len({row["ordinal"] for row in data["rows"]}) != len(data["rows"]):
        raise ValueError("Repeated screening source row")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    data = build(args.database)
    check(data)
    if args.publish:
        OUT.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    elif data != json.loads(OUT.read_bytes()):
        raise ValueError("Different published cohort")
    print("Verified", len(data["rows"]), "pairs and", len(data["methods"]), "score columns")

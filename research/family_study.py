"""Compare calculated gaps at fixed reduced stoichiometry in the full PBE release.

Stream the existing family index in composition order. The minimum reported
formation energy anchors each group even when that calculation lacks a gap.
Each eligible composition casts one vote per window, regardless of row count.
"""

import argparse
from contextlib import closing
from itertools import groupby
import json
from pathlib import Path
import sqlite3
import time

from research.alexandria import digest
from research.sources import ATLAS

WINDOWS = [0, 5, 10, 25, 50, 75, 100, 150, 200]
SPREADS = [0.1, 0.25, 0.5, 1, 2]
BINS = ["1", "2", "3", "4", "5+"]
EPS = 1e-12
ROOT = Path(__file__).resolve().parent


def identity(db):
    sha = digest(db)
    if sha != json.loads((ROOT / "release.json").read_bytes())["database_sha256"]:
        raise ValueError("Expected the released Alexandria database")
    return dict(
        database=sha,
        script=digest(Path(__file__)),
        links=digest(ATLAS / "links.json"),
        windows=WINDOWS,
        spreads=SPREADS,
        bins=BINS,
    )


def empty():
    return {
        "records": 0,
        "compositions": 0,
        "missingFormation": 0,
        "missingGap": 0,
        "missingEither": 0,
        "maxRecords": 0,
        "windows": [
            dict(
                records=0,
                represented=0,
                compared=0,
                positive=0,
                crosses=0,
                spread=[0] * len(SPREADS),
                withinGroup=[0] * len(SPREADS),
            )
            for _ in WINDOWS
        ],
    }


def accumulate(summary, rows):
    """Rows are (space group, gap, formation). Energies are in eV per atom."""
    summary["records"] += len(rows)
    summary["compositions"] += 1
    summary["maxRecords"] = max(summary["maxRecords"], len(rows))
    known = []
    ref = float("inf")
    for sg, gap, energy in rows:
        if energy is None:
            summary["missingFormation"] += 1
        else:
            ref = min(ref, energy)
        if gap is None:
            summary["missingGap"] += 1
        if gap is None or energy is None:
            summary["missingEither"] += 1
        else:
            known.append((energy, gap, sg))
    if not known:
        return
    known.sort(key=lambda row: row[0])
    lo, hi = float("inf"), -float("inf")
    groups = {}
    same = k = 0
    for window, box in zip(WINDOWS, summary["windows"], strict=True):
        while k < len(known) and known[k][0] - ref <= window / 1000 + EPS:
            _, gap, sg = known[k]
            k += 1
            lo, hi = min(lo, gap), max(hi, gap)
            if sg is not None and 1 <= sg <= 230:
                a, b = groups.get(sg, (gap, gap))
                a, b = min(a, gap), max(b, gap)
                groups[sg] = (a, b)
                same = max(same, b - a)
        box["records"] += k
        box["represented"] += int(k > 0)
        if k < 2:
            continue
        box["compared"] += 1
        box["positive"] += int(hi >= 0.1)
        box["crosses"] += int(lo < 0.1 <= hi)
        for i, cutoff in enumerate(SPREADS):
            if hi - lo + EPS < cutoff:
                break
            box["spread"][i] += 1
            box["withinGroup"][i] += int(same + EPS >= cutoff)


def walk(db, linked, state, write, interval=10000):
    query = """SELECT composition,sg,gap,formation FROM material INDEXED BY family
               WHERE composition>? ORDER BY composition,sg"""
    cursor = db.execute(query, (state["last"],))
    for i, (key, group) in enumerate(groupby(cursor, key=lambda v: v[0]), 1):
        rows = [row[1:] for row in group]
        bucket = min(5, sum("A" <= v <= "Z" for v in key)) - 1
        if bucket < 0 or key <= state["last"]:
            raise ValueError("Invalid database composition order")
        accumulate(state["all"][bucket], rows)
        if key in linked:
            accumulate(state["linked"][bucket], rows)
        state["last"] = key
        if i % interval == 0:
            write(state)
    write(state)


def start():
    return {"last": "", **{k: [empty() for _ in BINS] for k in ("all", "linked")}}


def run(path, cache):
    cache.mkdir(parents=True, exist_ok=True)
    header = identity(path)
    linked = {v["composition"] for v in json.loads((ATLAS / "links.json").read_bytes())}
    snapshot = cache / "progress.json"
    state = start()
    if snapshot.exists():
        saved = json.loads(snapshot.read_bytes())
        if saved["identity"] != header:
            raise ValueError("Choose a new cache for the changed input or script")
        state = saved["state"]
    t = time.monotonic()

    def write(current):
        tmp = snapshot.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(identity=header, state=current)))
        tmp.replace(snapshot)
        print(
            sum(v["compositions"] for v in current["all"]),
            sum(v["records"] for v in current["all"]),
            current["last"],
            round(time.monotonic() - t, 2),
            flush=True,
        )

    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA cache_size=-16384")
        walk(db, linked, state, write)
    pop = json.loads((ATLAS / "population.json").read_bytes())
    if (
        sum(v["compositions"] for v in state["all"]) != pop["composition_count"]
        or sum(v["records"] for v in state["all"]) != pop["rows"]
        or sum(v["compositions"] for v in state["linked"]) != len(linked)
    ):
        raise ValueError("Incomplete population")
    del state["last"]
    (ATLAS / "family_study.json").write_text(
        json.dumps({**header, **state}, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    run(args.database, args.cache)

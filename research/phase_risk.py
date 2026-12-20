"""Audit sensitivity of semiconductor screens to nearby same-composition calculations."""

import argparse
import json
import sqlite3
from bisect import bisect_left
from collections import Counter
from contextlib import closing
from itertools import groupby
from math import isfinite
from pathlib import Path

from research.alexandria import MANIFEST, digest
from research.sources import ATLAS

DATABASE = "9f5162b5b425baccf3685c5f4b9fe907509a5bd7df60ab3d89cccf289bc55f2c"
WINDOWS = [0, 5, 10, 25, 50, 75, 100, 150, 200]
SCREENS = [
    ("Near-direct", 0.5, 3.0, 0.05, 0.05),
    ("Narrow window", 1.0, 2.0, 0.05, 0.05),
    ("Wide gap", 3.0, None, 0.05, None),
    ("Any directness", 0.5, 3.0, 0.05, None),
]
STATES = ["none", "single", "agree", "mixed", "unknown"]
COLUMNS = "composition,id,sg,formation,gap,direct,hull,shard,ordinal"
CREDIT = (
    "Alexandria Materials Database PBE 2025.07.02, Cavignac et al., "
    "doi:10.1088/2515-7639/ae6620. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. "
    "SPECTRA grouped scalar predictions by reduced composition and relative formation energy."
)


def decision(row, rule):
    _, lo, hi, hull_max, margin = rule
    gap, direct, hull = row[4:7]
    if gap is None or hull is None or (margin is not None and direct is None):
        return None
    return (
        lo <= gap
        and (hi is None or gap <= hi)
        and 0 <= hull <= hull_max
        and (margin is None or gap <= direct <= gap + margin + 1e-10)
    )


def trajectory(rows, rule):
    """Rows sorted by formation then ID. A missing formation energy makes membership uncertain."""
    if any(r[3] is None for r in rows):
        return [(4, 0, 0, 0)] * len(WINDOWS)
    i = passed = failed = missing = 0
    groups = set()
    series = []
    for limit in WINDOWS:
        while i < len(rows) and (rows[i][3] - rows[0][3]) * 1000 <= limit + 1e-9:
            row = rows[i]
            ok = decision(row, rule)
            if ok is None:
                missing += 1
            elif ok:
                passed += 1
            else:
                failed += 1
            if row[2] and 1 <= row[2] <= 230:
                groups.add(row[2])
            i += 1
        state = 4 if missing else 0 if not passed else 3 if failed else 1 if i == 1 else 2
        series.append((state, i, passed, len(groups)))
    return series


def initial():
    return dict(
        counts=[0] * 5,
        transitions=[0] * 25,
        multiGroup=0,
        rows=0,
        passes=0,
        examples={"agree": [], "mixed": []},
    )


def build(db, *, emit=None, progress=None):
    # Read the projection sequentially. SQLite spills the sort to a temporary
    # file instead of forcing millions of random page reads on a remote disk.
    query = f"SELECT {COLUMNS} FROM material NOT INDEXED ORDER BY composition"
    cells = [[[initial() for _ in WINDOWS] for _ in range(5)] for _ in SCREENS]
    totals = Counter()
    # Families with no possible hit under any rule share one trajectory.
    # Accumulate the window in which each observation first becomes visible.
    rejects = [[0] * (len(WINDOWS) + 1) for _ in range(5)]
    for key, group in groupby(db.execute(query), key=lambda r: r[0]):
        rows = sorted(group, key=lambda r: (r[3] is None, r[3], r[1]))
        totals["rows"] += len(rows)
        totals["compositions"] += 1
        if progress and totals["compositions"] % 250000 == 0:
            progress(dict(totals))
        b = min(5, sum(c.isupper() for c in key)) - 1
        if b < 0 or any(not isfinite(x) for r in rows for x in r[3:7] if x is not None):
            raise ValueError("Malformed input at " + key)
        if all(None not in r[3:7] and (r[4] < 0.5 or r[6] < 0 or r[6] > 0.05) for r in rows):
            rejects[b][-1] += 1
            for r in rows:
                i = bisect_left(WINDOWS, (r[3] - rows[0][3]) * 1000 - 1e-9)
                if i < len(WINDOWS):
                    rejects[b][i] += 1
            continue
        for s, rule in enumerate(SCREENS):
            prior = None
            for w, (state, n, hits, sg) in enumerate(trajectory(rows, rule)):
                cell = cells[s][b][w]
                cell["counts"][state] += 1
                cell["rows"] += n
                cell["passes"] += hits
                if prior is not None:
                    cell["transitions"][5 * prior + state] += 1
                prior = state
                if state == 2 and sg > 1:
                    cell["multiGroup"] += 1
                if state in (2, 3):
                    # Prefer multiple space groups, then more observations, then smaller key.
                    best = cell["examples"][STATES[state]]
                    rank = (-sg, -n, key)
                    if len(best) < 3 or rank < best[-1]:
                        best.append(rank)
                        best.sort()
                        del best[3:]
                if emit and state in (1, 2, 3):
                    emit(s, w, key, STATES[state], n, hits, sg, rows)
    for screen in cells:
        for group, excluded in zip(screen, rejects, strict=True):
            n = 0
            for i, cell in enumerate(group):
                n += excluded[i]
                cell["rows"] += n
                cell["counts"][0] += excluded[-1]
                if i:
                    cell["transitions"][0] += excluded[-1]
    keys = set()
    for screen in cells:
        for group in screen:
            for cell in group:
                for label, ranked in cell["examples"].items():
                    keys.update(t[2] for t in ranked)
                    cell["examples"][label] = [t[2] for t in ranked]
    examples = {}
    for key in sorted(keys):
        rows = list(
            db.execute(
                f"SELECT {COLUMNS} FROM material WHERE composition=? ORDER BY formation,id", (key,)
            )
        )
        examples[key] = [r[1:] for r in rows if (r[3] - rows[0][3]) * 1000 <= 200 + 1e-9]
    return dict(
        version=1,
        database=DATABASE,
        credit=CREDIT,
        totals=dict(totals),
        windows=WINDOWS,
        screens=SCREENS,
        states=STATES,
        bins=["1", "2", "3", "4", "5+"],
        cells=cells,
        columns=COLUMNS.split(",")[1:],
        examples=examples,
    )


def run(path, output, check=False):
    if digest(path) != DATABASE:
        raise ValueError("Expected the pinned, unmodified PBE index")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-8192")
        data = build(db, progress=lambda v: print(v, flush=True))
    if data["totals"] != dict(rows=5777914, compositions=3258894):
        raise ValueError("Missing release data")
    data["manifest"] = digest(MANIFEST)
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    if check:
        if raw != output.read_bytes():
            raise ValueError("Phase risk study differs from the index")
    else:
        output.write_bytes(raw)
    print(data["totals"], len(data["examples"]), "examples,", len(raw), "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("--output", type=Path, default=ATLAS / "phase_risk.json")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.database, args.output, args.check)

"""Count changes from moving one Studio slider one tick on a verified screen."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from research.replay_screen import MOUNTED, equal, replay, require

# Integer millielectronvolts avoid drifting across inclusive decimal cutoffs.
STEPS = {"gap_min": 50, "gap_max": 50, "direct_margin": 5, "max_hull": 5}


def variants(filters, on_hull):
    for field, step in STEPS.items():
        if field == "max_hull" and on_hull:
            continue
        n = round(filters[field] * 1000)
        require(n / 1000 == filters[field] and n % step == 0, f"Off-grid slider {field}")
        for delta in (-step, step):
            value = (n + delta) / 1000
            f = filters | {field: value}
            if (
                0 <= f["gap_min"] <= f["gap_max"] <= 10
                and 0 <= f["direct_margin"] <= 1
                and 0 <= f["max_hull"] <= 0.3
            ):
                yield field, value, f


def summary(rows, filters, *, on_hull=False, ids=False):
    """Rows must be grouped by composition, after fixed categorical filters."""
    options = list(variants(filters, on_hull))
    settings = [filters] + [f for _, _, f in options]
    bounds = [(f["gap_min"], f["gap_max"], f["direct_margin"], f["max_hull"]) for f in settings]
    size = len(settings)
    # The two trailing bins count the intersection and union at row level.
    counts = [0] * (size + 2)
    compositions = [0] * len(counts)
    previous = None
    seen = 0
    shared = []
    for composition, gap, upper, direct, hull, key, lower in rows:
        if previous != composition:
            previous, seen = composition, 0
        mask = 0
        if hull < 0 or direct < gap:
            continue
        for i, (lo, hi, margin, cap) in enumerate(bounds):
            if lo <= lower and upper <= hi and direct <= gap + margin + 1e-10 and hull <= cap:
                mask |= 1 << i
        if not mask:
            continue
        if mask == (1 << size) - 1:
            mask |= 1 << size
            if ids:
                shared.append(key)
        mask |= 1 << (size + 1)
        for i in range(len(counts)):
            if mask & (1 << i):
                counts[i] += 1
                if not seen & (1 << i):
                    compositions[i] += 1
        seen |= mask

    def totals(index):
        return dict(calculations=counts[index], compositions=compositions[index])

    # Moving one inclusive bound always produces a subset or a superset.
    changes = [
        dict(
            field=field,
            value=value,
            **totals(i),
            gained=max(0, counts[i] - counts[0]),
            lost=max(0, counts[0] - counts[i]),
        )
        for i, (field, value, _) in enumerate(options, 1)
    ]
    result = dict(version=1, baseline=totals(0), always=totals(-2), any=totals(-1), changes=changes)
    if ids:
        result["commonIds"] = sorted(shared)
    return result


def bundled(rows, filters, on_hull):
    def stream():
        for row in sorted(rows, key=lambda r: r["composition"]):
            gaps = (row["gap"], row["opt"], row["mbj"]) if "jid" in row else (row["gap"],)
            # In a pair only the PBE gap is compared with the PBE direct gap.
            yield (
                row["composition"],
                row["gap"],
                max(gaps),
                row["direct"],
                max(row["hull"], row.get("reconstructed", row["hull"])),
                row["id"],
                min(gaps),
            )

    return summary(stream(), filters, on_hull=on_hull, ids=True)


def mounted(database, filters):
    options = [filters] + [f for _, _, f in variants(filters, False)]
    envelope = dict(filters)
    for field in STEPS:
        choose = min if field == "gap_min" else max
        envelope[field] = choose(f[field] for f in options)
    sql = """SELECT composition,gap,gap,direct,hull,id,gap FROM material NOT INDEXED
             WHERE gap BETWEEN :gap_min AND :gap_max AND hull BETWEEN 0 AND :max_hull
             AND direct BETWEEN gap AND gap+:direct_margin+1e-10
             AND (:space_group IS NULL OR sg=:space_group)
             AND (:element IS NULL OR instr('-'||system||'-','-'||:element||'-')>0)
             ORDER BY composition"""
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.execute("PRAGMA temp_store=FILE")
        return summary(db.execute(sql, envelope), filters)


def run(page, database):
    from research.screen_cohort import CREDIT

    raw = page.read_bytes()
    data = json.loads(raw)
    require(data["source"] == MOUNTED, "Use a Full PBE database page")
    before = database.stat()
    replay(data, database)
    result = mounted(database, data["filters"])
    after = database.stat()
    require(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
        "Database changed during replay",
    )
    assets = json.loads(Path(__file__).with_name("asset_manifest.json").read_bytes())
    return dict(
        source=MOUNTED,
        credit=CREDIT,
        artifact_revision=assets["revision"],
        direct_tolerance_eV=1e-10,
        filters=data["filters"],
        units=data["units"],
        page_sha256=hashlib.sha256(raw).hexdigest(),
        database_sha256=assets["database"]["alexandria.sqlite"][1],
        sensitivity=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--verify", type=Path, help="Compare with a saved JSON result")
    args = parser.parse_args()
    try:
        report = run(args.page, args.database)
        if args.verify:
            require(
                equal(json.loads(args.verify.read_bytes()), report), "Report differs from replay"
            )
            print("Verified full-index slider sensitivity")
        else:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (KeyError, TypeError, ValueError, OverflowError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))

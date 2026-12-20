"""Check the authenticated paired atlas and exact default window on the pinned PBE release."""

from collections import Counter
from contextlib import closing
from decimal import Decimal
import math
import sqlite3

from research.catalog import count_direct_window
from research.replay_screen import ATLAS, equal, require

PROJECTION = ("id", "formula", "sg", "gap", "direct", "hull", "shard", "ordinal", "composition")


def check_crosswalk(db, links, geometry):
    """Verify every PBE side of the joins, without inferring JARVIS structural identity."""
    require(len(links) == len(geometry) == 4646, "Unexpected paired release size")
    for keys in (("id",), ("jid",), ("composition", "sg")):
        require(
            len({tuple(r[k] for k in keys) for r in links}) == len(links), "Repeated crosswalk key"
        )
    require(set(geometry) == {r["id"] for r in links}, "Missing geometry record")
    sql = "SELECT " + ",".join(PROJECTION) + " FROM material WHERE composition=? AND sg=? LIMIT 2"
    grades = Counter()
    for r in sorted(links, key=lambda row: (row["composition"], row["sg"])):
        label = r["id"]
        matches = db.execute(sql, (r["composition"], r["sg"])).fetchall()
        require(len(matches) == 1, f"Non-unique PBE reference for {label}")
        observed = dict(zip(PROJECTION, matches[0], strict=True))
        require(
            equal(observed, {k: r[k] for k in PROJECTION}), f"PBE projection differs for {label}"
        )
        require(r["opt"] >= 0.1 and r["mbj"] >= 0.1 and r["hull"] >= 0, f"Ineligible pair {label}")
        entry = geometry[label]
        grade = entry["geometry"]
        ratio = entry["volume_ratio"]
        require(math.isfinite(ratio) and ratio > 0, "Invalid per-atom volume ratio")
        require(
            grade != "close" or 0.9 <= ratio <= 1.1, f"Close match outside volume bound for {label}"
        )
        grades[grade] += 1
    require(grades == {"close": 3789, "loose": 646, "unresolved": 211}, "Geometry counts differ")
    return grades


def exact_window(db):
    """Use the decimal values reported by this release to check inclusive membership."""
    sql = """SELECT id,gap,direct,sg,direct-gap BETWEEN 0 AND 0.05,
             direct BETWEEN gap AND gap+0.05+1e-10 FROM material NOT INDEXED
             WHERE gap BETWEEN 0.5 AND 3 AND hull BETWEEN 0 AND 0.05 AND direct IS NOT NULL"""
    limit = Decimal("0.05")
    exact = legacy = ties = 0
    excluded = []
    for key, gap, direct, sg, old, current in db.execute(sql):
        margin = Decimal(str(direct)) - Decimal(str(gap))
        inside = 0 <= margin <= limit
        require(bool(current) == inside, f"Direct threshold differs from decimal data at {key}")
        exact += int(inside)
        legacy += old
        ties += int(margin == limit)
        if bool(old) != inside:
            require(not old and margin == limit, f"Unexpected legacy difference at {key}")
            excluded.append((key, gap, sg))
    require(count_direct_window(db) == exact, "Catalog direct gap count")
    return exact, legacy, ties, excluded


def check(client, root, database, verify_source):
    # Called after check_screen_parity.verify_index has checked the entire release digest.
    def get(name):
        reply = client.get(root + "/atlas/" + name)
        reply.raise_for_status()
        require(
            reply.content == (ATLAS / (name + ".json")).read_bytes(), "Atlas bytes differ: " + name
        )
        return reply.json()

    population = get("population")
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        grades = check_crosswalk(db, get("links"), get("geometry"))
        exact, legacy, ties, edges = exact_window(db)
    require(
        (exact, legacy, ties, len(edges)) == (115590, 115560, 59, 30), "Default membership changed"
    )
    require(population["direct_window"] in (legacy, exact), "Unrecognized population count")
    for key, gap, sg in edges:
        for margin in (0.045, 0.05):
            body = dict(
                gap_min=gap,
                gap_max=gap,
                space_group=sg,
                direct_margin=margin,
                max_hull=0.05,
                limit=200,
                offset=0,
            )
            reply = client.post(root + "/screen", json=body)
            reply.raise_for_status()
            data = reply.json()
            require(not data["more"], f"Boundary query truncated at {key}")
            selected = [r for r in data["rows"] if r["id"] == key]
            require(len(selected) == int(margin == 0.05), f"Incorrect margin for {key}")
            if selected:
                verify_source(selected[0])
    print(
        f"Verified {sum(grades.values()):,} unique PBE joins and {ties:,} exact 50 meV ties. "
        f"All {len(edges)} historical exclusions passed 50 meV and failed 45 meV."
    )

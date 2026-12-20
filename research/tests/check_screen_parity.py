"""Compare the actual Studio selector with authenticated on-hull pages.

Called by check_mounted_studio.py --parity. Keep the release DB immutable.
"""

from contextlib import closing
from typing import NamedTuple
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryFile

from research.alexandria import digest
from research.replay_screen import FIELDS, equal, require

BASE = dict(gap_min=0.5, gap_max=3, direct_margin=0.05, max_hull=0, space_group=None, element=None)
# Only the first case uses the broader API bounds to cover the whole projection.
CASES = [
    dict(gap_min=0.1, gap_max=30, direct_margin=30),
    {},
    dict(element="C"),
    dict(element="Cl"),
    dict(space_group=225),
    dict(element="Si", space_group=227),
    dict(gap_min=0.1, gap_max=0.1, direct_margin=0),
    dict(gap_min=0.1, gap_max=0.1, direct_margin=0.1586),
    dict(gap_min=9.9999, gap_max=9.9999),
]


class Location(NamedTuple):
    offset: int
    order: tuple
    composition: str


def verify_index(database):
    meta = json.loads((Path(__file__).resolve().parents[1] / "asset_manifest.json").read_bytes())
    size, expected = meta["database"]["alexandria.sqlite"]
    require(database.stat().st_size == size and digest(database) == expected, "Different release")


def compare_records(stream, database):
    # Force an independent sequential scan. Keep the projected rows on disk and
    # retain only lookup offsets, API ordering keys and composition labels.
    sql = f"""SELECT rowid,{','.join(FIELDS)} FROM material NOT INDEXED
              WHERE hull=0 AND gap>=0.1 AND direct>=gap ORDER BY gap,id"""
    index = {}
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        for rowid, *values in db.execute(sql):
            offset = stream.tell()
            record = json.loads(stream.readline())
            key = values[0]
            require(key not in index, f"Repeated ID at {key}")
            require(
                equal(record, dict(zip(FIELDS, values, strict=True))),
                f"Projection differs at {key}",
            )
            order = record["gap"], record["hull"], record["direct"], rowid
            index[key] = Location(offset, order, record["composition"])
    require(len(index) == 58546, "Portable release count differs")
    return index


def compare_pages(client, url, filters, ids, index, stream, verify_source):
    require(
        all(index[a].offset < index[b].offset for a, b in zip(ids, ids[1:])), "Portable row order"
    )
    ordered = sorted(ids, key=lambda key: index[key].order)
    # Advance the inclusive lower bound with each page and skip only records
    # tied with the preceding last gap. This keeps offsets under the API cap.
    offset = 0
    start = 0
    lower = filters["gap_min"]
    pages = 0
    while True:
        params = filters | dict(gap_min=lower, limit=200, offset=offset)
        reply = client.post(url, json=params)
        require(reply.is_success, f"Screen request failed at row {start}: {reply.text[:180]}")
        page = reply.json()
        pages += 1
        require(equal(page["query"], params), "Changed response filters")
        expected = ordered[start : start + 200]
        rows = page["rows"]
        require(
            [r["id"] for r in rows] == expected,
            f"Membership or order differs at {start} for {params}",
        )
        for row in rows:
            verify_source(row)
            projected = {k: row[k] for k in FIELDS}
            stream.seek(index[row["id"]].offset)
            require(equal(projected, json.loads(stream.readline())), f"Page differs at {row['id']}")
        start += len(rows)
        require(page["more"] is (start < len(ordered)), "Page continuation mismatch")
        if not page["more"]:
            return pages
        last = rows[-1]["gap"]
        offset = (offset if lower == last else 0) + sum(r["gap"] == last for r in rows)
        lower = last


def check(client, root, database, verify_source):
    from research.tests.check_crystal_release import check as check_release

    verify_index(database)
    check_release(client, root, database, verify_source)
    response = client.get(root + "/atlas/portable")
    require(response.is_success, "Authenticated atlas unavailable")
    queries = [BASE | opts for opts in CASES]
    with TemporaryFile() as stream:
        subprocess.run(
            [
                "node",
                "--max-old-space-size=128",
                "--max-semi-space-size=3",
                str(Path(__file__).with_name("portable_screens.mjs")),
                json.dumps(queries),
            ],
            input=response.content,
            stdout=stream,
            check=True,
            timeout=120,
        )
        del response
        stream.seek(0)
        index = compare_records(stream, database)
        screens = json.loads(stream.readline())
        require(not stream.read(1), "Unexpected data after query results")
        require(len(screens[0]) == 58546 and len(screens[1]) == 22435, "Baseline screen differs")
        require(
            len({index[k].composition for k in screens[1]}) == 22425, "Composition count differs"
        )
        require("agm003191273" in screens[7] and not screens[-1], "Missing boundary or empty case")
        pages = 0
        for query, ids in zip(queries, screens, strict=True):
            pages += compare_pages(
                client, root + "/screen", query, ids, index, stream, verify_source
            )
    print(
        f"Matched {len(index):,} projected records across {len(queries)} screens and "
        f"{pages} authenticated pages"
    )

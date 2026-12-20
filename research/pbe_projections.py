"""Reconstruct all 58 scalar CSV projections directly from the restored index.

The original import recorded separate source-archive and scalar CSV digests.
This check can verify the CSV projection without retaining a CSV copy or
accessing the upstream archives. Read one row at a time in insertion order.
"""

import argparse
from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from research.alexandria import MANIFEST


ROWS = """SELECT id,formula,composition,system,sg,sites,gap,direct,hull,formation,volume,
                 shard,ordinal FROM material NOT INDEXED ORDER BY rowid"""


class ByteCount:
    def __init__(self):
        self.sha = sha256()
        self.size = 0

    def write(self, row):
        data = row.encode("utf-8")
        self.sha.update(data)
        self.size += len(data)
        return len(row)


def check_rows(rows, sources, *, progress=None, visit=None):
    rows = iter(rows)
    records = 0
    projections = []
    failed = []
    for shard, source in enumerate(sources):
        sink = ByteCount()
        csv_out = csv.writer(sink, lineterminator="\r\n")
        for ordinal in range(source["rows"]):
            row = next(rows, None)
            if row is None:
                raise ValueError(f"Missing record at shard {shard}, position {ordinal}")
            if row[-2:] != (shard, ordinal):
                raise ValueError(
                    f"Unexpected position for {row[0]} at shard {shard}, position {ordinal}"
                )
            csv_out.writerow(row)
            if visit is not None:
                visit(row)
            records += 1
        actual = sink.sha.hexdigest()
        if actual != source["projection"]:
            failed.append(shard)
        projections.append(
            dict(
                shard=shard,
                rows=source["rows"],
                bytes=sink.size,
                sha256=actual,
                matches=actual == source["projection"],
            )
        )
        if progress:
            progress(projections[-1])
    if next(rows, None) is not None:
        raise ValueError("Unexpected records after the final source shard")
    if failed:
        raise ValueError(f"CSV projection digests differ for shards {failed}")
    return dict(rows=records, bytes=sum(row["bytes"] for row in projections), shards=projections)


def first_shard(path, visit):
    """Feed the original first-shard records to a consumer and verify their CSV digest."""
    source = json.loads(MANIFEST.read_bytes())[0]
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        metadata = db.execute("SELECT file,sha256,rows FROM source WHERE shard=0").fetchone()
        if metadata != (source["file"], source["sha256"], source["rows"]):
            raise ValueError("Unexpected first shard")
        rows = db.execute(ROWS + " LIMIT ?", (source["rows"],))
        result = check_rows(rows, [source], visit=visit)
        return result["shards"][0]["sha256"]


def verify(path, progress=None):
    sources = json.loads(MANIFEST.read_bytes())
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        expected = [(i, s["file"], s["sha256"], s["rows"]) for i, s in enumerate(sources)]
        if (
            db.execute("SELECT shard,file,sha256,rows FROM source ORDER BY shard").fetchall()
            != expected
        ):
            raise ValueError("Source table differs from the import record")
        rows = db.execute(ROWS)
        return check_rows(rows, sources, progress=progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    result = verify(args.database, lambda r: print(json.dumps(r), flush=True))
    print(
        "Verified",
        len(result["shards"]),
        "shards,",
        result["rows"],
        "rows,",
        result["bytes"],
        "bytes",
    )

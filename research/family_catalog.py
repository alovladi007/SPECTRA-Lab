"""Preserve every PBE alternative of the composition of each paired calculation."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from research.alexandria import digest
from research.sources import ATLAS

FIELDS = ("id", "sg", "gap", "direct", "hull", "formation", "shard", "ordinal")
TARGET = ATLAS / "families.json"
BASE = Path(__file__).resolve().parent


def query(db, composition):
    return db.execute(
        """SELECT id,sg,gap,direct,hull,formation,shard,ordinal
           FROM material WHERE composition=?
           ORDER BY formation IS NULL, formation, id""",
        (composition,),
    )


def pack(db, compositions):
    columns = {key: [] for key in FIELDS}
    offsets = [0]
    for key in compositions:
        for record in query(db, key):
            mid = record[0]
            if len(mid) != 12 or not mid.startswith("agm") or not mid[3:].isdigit():
                raise ValueError("Unexpected Alexandria ID")
            for field, value in zip(FIELDS, record, strict=True):
                columns[field].append(int(mid[3:]) if field == "id" else value)
        if offsets[-1] == len(columns["id"]):
            raise ValueError(f"No results for {key}")
        offsets.append(len(columns["id"]))
    return dict(keys=compositions, offsets=offsets, columns=columns)


def release(db_path):
    db_sha = digest(db_path)
    if db_sha != json.loads((BASE / "release.json").read_bytes())["database_sha256"]:
        raise ValueError("Wrong database")
    links = json.loads((ATLAS / "links.json").read_bytes())
    keys = sorted({r["composition"] for r in links})
    uri = db_path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        data = pack(db, keys)
    data.update(database=db_sha, links=digest(ATLAS / "links.json"), script=digest(Path(__file__)))
    TARGET.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"{len(keys)} compositions, {data['offsets'][-1]} calculations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    release(parser.parse_args().database)

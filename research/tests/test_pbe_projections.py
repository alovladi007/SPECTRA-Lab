"""Known CSV bytes, record provenance and shard boundaries."""

import hashlib
import sqlite3
from contextlib import closing
import json

import pytest

from research import pbe_projections as projections
from research.alexandria import COLUMNS


@pytest.fixture()
def records():
    rows = [
        ("agm000000001", 'A,"B"', "Ar1", "Ar", 1, 1, None, None, 0.0, -1.1, 10.0, 0, 0),
        ("agm000000002", "Cu", "Cu1", "Cu", 225, 4, 0.0, 0.0, 0.1, -0.1, 18.0, 0, 1),
        ("agm000000003", "Fe", "Fe1", "Fe", 229, 2, 0.0, 0.0, 0.0, 0.0, 12.0, 1, 0),
    ]
    first = (
        b'agm000000001,"A,""B""",Ar1,Ar,1,1,,,0.0,-1.1,10.0,0,0\r\n'
        b"agm000000002,Cu,Cu1,Cu,225,4,0.0,0.0,0.1,-0.1,18.0,0,1\r\n"
    )
    second = b"agm000000003,Fe,Fe1,Fe,229,2,0.0,0.0,0.0,0.0,12.0,1,0\r\n"
    sources = [
        dict(file=str(i), sha256="f" * 64, rows=2 - i, projection=hashlib.sha256(data).hexdigest())
        for i, data in enumerate([first, second])
    ]
    return rows, sources, len(first) + len(second)


def test_from_sqlite(tmp_path, records, monkeypatch):
    rows, sources, size = records
    path = tmp_path / "index with spaces.sqlite"
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(sources))
    monkeypatch.setattr(projections, "MANIFEST", manifest)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE material (" + COLUMNS + ")")
        db.execute("CREATE TABLE source (shard, file, sha256, rows)")
        db.executemany("INSERT INTO material VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        db.executemany(
            "INSERT INTO source VALUES (?,?,?,?)",
            [(i, s["file"], s["sha256"], s["rows"]) for i, s in enumerate(sources)],
        )
        db.commit()
    before = path.read_bytes()
    result = projections.verify(path)
    assert result["rows"] == 3 and result["bytes"] == size
    assert [s["shard"] for s in result["shards"]] == [0, 1]
    assert path.read_bytes() == before
    sources[0]["sha256"] = "b" * 64
    manifest.write_text(json.dumps(sources))
    with pytest.raises(ValueError, match="Source table"):
        projections.verify(path)


def test_reject_missing_duplicate_reordered_and_extra(records):
    rows, sources, _ = records
    with pytest.raises(ValueError, match="Missing record"):
        projections.check_rows(rows[:-1], sources)
    with pytest.raises(ValueError, match="Unexpected position"):
        projections.check_rows([rows[0], rows[0], rows[2]], sources)
    with pytest.raises(ValueError, match="Unexpected position"):
        projections.check_rows(list(reversed(rows)), sources)
    with pytest.raises(ValueError, match="after the final"):
        projections.check_rows(rows + [rows[-1]], sources)


def test_same_counts_but_changed_projection(records):
    rows, sources, _ = records
    rows[1] = (*rows[1][:6], 1.0, *rows[1][7:])
    rows[2] = (*rows[2][:6], 2.0, *rows[2][7:])
    with pytest.raises(ValueError, match=r"shards \[0, 1\]"):
        projections.check_rows(rows, sources)

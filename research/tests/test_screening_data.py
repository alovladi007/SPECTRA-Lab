"""Offline model inputs should match the importer, including zero and missing gaps."""

import csv
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from research import pbe_projections
from research.alexandria import COLUMNS
from research.screening_data import dataset, fold, split_and_digest


@pytest.fixture()
def sources(tmp_path, monkeypatch):
    systems = {}
    for i in range(200):
        name = f"system-{i}"
        systems.setdefault(fold(name), name)
    rows = []
    for f in (0, 1, 2):
        for gap in (None, 0.0, 0.5):
            i = len(rows)
            rows.append((str(i), "Si", "Si1", systems[f], 227, 2, gap, 1.0, 0.0, -1.0, 9.5, 0, i))
    projection = tmp_path / "00000.csv"
    with projection.open("w", newline="") as output:
        csv.writer(output).writerows(rows)
    record = dict(
        file="example",
        sha256="a" * 64,
        rows=len(rows),
        projection=sha256(projection.read_bytes()).hexdigest(),
    )
    manifest = tmp_path / "source.json"
    manifest.write_text(json.dumps([record]))
    monkeypatch.setattr(pbe_projections, "MANIFEST", manifest)
    with closing(sqlite3.connect(tmp_path / "alexandria.sqlite")) as db:
        db.execute("CREATE TABLE material (" + COLUMNS + ")")
        db.execute("CREATE TABLE source (shard, file, sha256, rows)")
        db.executemany("INSERT INTO material VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        db.execute(
            "INSERT INTO source VALUES (0, ?, ?, ?)", (record["file"], record["sha256"], len(rows))
        )
        db.commit()
    return projection


def test_csv_and_installed_database_produce_same_prompts_and_order(sources):
    root = sources.parent
    before, fingerprint = split_and_digest(root, 2, 2)
    assert fingerprint == sha256(sources.read_bytes()).hexdigest()
    sources.unlink()
    after, verified = split_and_digest(root, 2, 2)
    assert verified == fingerprint
    assert before == after == dataset(root, 2, 2)
    assert len({r[3] for part in after for r in part}) == 3
    for part in after:
        assert sorted(v[2] for v in part) == [0, 1]
        assert all(v[1] == "Si space group 227. PBE gap >= 0.5 eV? Answer yes or no:" for v in part)
    assert not sources.exists()


def test_unexpected_database_cannot_replace_source_csv(sources):
    root = sources.parent
    expected = split_and_digest(root, 2, 2)
    with closing(sqlite3.connect(root / "alexandria.sqlite")) as db:
        db.execute("UPDATE material SET formula='wrong' WHERE ordinal=1")
        db.commit()
    assert split_and_digest(root, 2, 2) == expected
    sources.unlink()
    with pytest.raises(ValueError, match="projection digests"):
        split_and_digest(root, 2, 2)
    with closing(sqlite3.connect(root / "alexandria.sqlite")) as db:
        db.execute("UPDATE source SET rows=10")
        db.commit()
    with pytest.raises(ValueError, match="first shard"):
        split_and_digest(root, 2, 2)


def test_missing_source_fails_before_model_load(tmp_path):
    with pytest.raises(FileNotFoundError, match="00000.csv or alexandria.sqlite"):
        split_and_digest(tmp_path, 2, 2)
    assert not list(tmp_path.iterdir())

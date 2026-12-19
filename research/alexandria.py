"""Stream Alexandria PBE structures to a compact, indexed, local research database."""

from __future__ import annotations

import argparse
import bz2
import csv
import hashlib
import json
import math
import io
import shutil
import sqlite3
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


BASE = "https://alexandria.icams.rub.de/data/pbe/2025.07.02/"
MANIFEST = Path(__file__).with_name("alexandria.json")
COLUMNS = """id text primary key, formula text, composition text, system text, sg integer,
             sites integer, gap real, direct real, hull real, formation real, volume real,
             shard integer, ordinal integer"""
FIELDS = ("band_gap_ind", "band_gap_dir", "e_above_hull", "e_form")


def signature(counts):
    """Integer reduced composition, independent of display formula and cell choice."""
    if not counts or any(not float(n).is_integer() or n <= 0 for n in counts.values()):
        raise ValueError(f"Non-integral occupation: {counts}")
    factor = math.gcd(*map(int, counts.values()))
    return "".join(f"{e}{int(counts[e]) // factor}" for e in sorted(counts))


def number(value):
    if value is None:
        return None
    return float(value) if math.isfinite(float(value)) else None


def project(entry, shard, ordinal):
    data = entry["data"]
    c = entry["composition"]
    return (
        data["mat_id"],
        data["formula"],
        signature(c),
        "-".join(sorted(c)),
        int(data["spg"]),
        int(data["nsites"]),
        *(number(data.get(k)) for k in FIELDS),
        number(entry["structure"]["lattice"]["volume"]),
        shard,
        ordinal,
    )


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def entries(raw, prefix='{"entries": ['):
    """Parse the upstream entries array, including nonstandard NaNs in stress tensors.

    Retain at most a chunk and a single incomplete structure. Never rewrite strings.
    """
    decoder = json.JSONDecoder(parse_constant=lambda _: None)
    stream = io.TextIOWrapper(raw, encoding="utf-8")
    buf = stream.read(1 << 20)
    if not buf.startswith(prefix):
        raise ValueError("Unexpected Alexandria envelope")
    offset = len(prefix)
    first = True
    while True:
        if len(buf) - offset < 1024:
            buf = buf[offset:] + stream.read(1 << 20)
            offset = 0
        while offset < len(buf) and buf[offset].isspace():
            offset += 1
        if buf[offset : offset + 1] == "]":
            # Read to EOF for bzip2 CRC verification.
            while stream.read(1 << 20):
                pass
            return
        if not first:
            if buf[offset : offset + 1] != ",":
                raise ValueError("Missing separator")
            offset += 1
            while offset < len(buf) and buf[offset].isspace():
                offset += 1
        first = False
        while True:
            try:
                obj, offset = decoder.raw_decode(buf, offset)
                break
            except json.JSONDecodeError:
                chunk = stream.read(1 << 20)
                if not chunk or len(buf) - offset > (32 << 20):
                    raise
                buf = buf[offset:] + chunk
                offset = 0
        yield obj


def prepare(job):
    root, shard, expected, download = job
    name = f"alexandria_{shard:05}.json.bz2"
    path = root / name
    if not path.exists() and download:
        partial = root / (name + ".part")
        with urllib.request.urlopen(BASE + name, timeout=180) as r, partial.open("wb") as out:
            shutil.copyfileobj(r, out)
        if expected and digest(partial) != expected["sha256"]:
            partial.unlink()
            raise ValueError(f"Downloaded checksum mismatch for {name}")
        partial.replace(path)
    checksum = digest(path)
    if expected and (expected["file"] != name or expected["sha256"] != checksum):
        raise ValueError(f"Checksum mismatch for {path}")
    dest = root / f"{shard:05}.csv"
    stamp = dest.with_suffix(".json")
    if dest.exists() and stamp.exists():
        try:
            cached = json.loads(stamp.read_text())
        except json.JSONDecodeError:
            cached = None
        if (
            isinstance(cached, dict)
            and expected
            and cached == expected
            and cached["projection"] == digest(dest)
        ):
            return cached
    tmp = dest.with_suffix(".partial")
    count = 0
    with bz2.open(path) as raw, tmp.open("w", newline="") as out:
        writer = csv.writer(out)
        for entry in entries(raw):
            writer.writerow(project(entry, shard, count))
            count += 1
    if not count or (expected and count != expected["rows"]):
        raise ValueError(f"Unexpected row count: {count}")
    meta = dict(file=name, sha256=checksum, rows=count, projection=digest(tmp))
    if expected and expected != meta:
        raise ValueError(f"Projection mismatch for {name}")
    tmp.replace(dest)
    partial = stamp.with_suffix(".stamp")
    partial.write_text(json.dumps(meta))
    partial.replace(stamp)
    print(name, count, flush=True)
    return meta


def assemble(root, metadata):
    temp = root / "build.sqlite"
    temp.unlink(missing_ok=True)
    db = sqlite3.connect(temp)
    try:
        db.execute("PRAGMA cache_size=-100000")
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("CREATE TABLE material (" + COLUMNS + ")")
        db.execute(
            "CREATE TABLE source (shard integer primary key, file text, sha256 text, rows integer)"
        )
        with db:
            for shard, m in enumerate(metadata):
                db.execute(
                    "INSERT INTO source VALUES (?,?,?,?)",
                    (shard, m["file"], m["sha256"], m["rows"]),
                )
                with (root / f"{shard:05}.csv").open(newline="") as f:
                    db.executemany(
                        "INSERT INTO material VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        ([v or None for v in row] for row in csv.reader(f)),
                    )
            db.execute("CREATE INDEX family ON material(composition, sg)")
            db.execute("CREATE INDEX screen ON material(gap,hull,direct)")
            db.execute("ANALYZE")
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Index integrity check failed")
    finally:
        db.close()
    temp.replace(root / "alexandria.sqlite")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    manifest = json.loads(MANIFEST.read_text())
    jobs = [(args.root, i, m, args.download) for i, m in enumerate(manifest)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        assemble(args.root, list(pool.map(prepare, jobs)))


if __name__ == "__main__":
    main()

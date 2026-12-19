"""Retrieve one PBE geometry by stable ID and export its source and POSCAR."""

from __future__ import annotations

import argparse
import bz2
import json
import re
import sqlite3
import urllib.request
import shutil
from contextlib import closing
from pathlib import Path

from research.alexandria import BASE, MANIFEST, digest, entries


def poscar(record):
    sites = record["structure"]["sites"]
    groups = {}
    for site in sites:
        (species,) = site["species"]
        if species["occu"] != 1.0:
            raise ValueError("Disordered occupation requires manual review")
        groups.setdefault(species["element"], []).append(site["abc"])
    if len(sites) != record["data"]["nsites"]:
        raise ValueError("Site count mismatch")
    lines = [record["data"]["mat_id"] + "  Alexandria PBE 2025.07.02", "1.0"]
    lines.extend(" ".join(map(str, row)) for row in record["structure"]["lattice"]["matrix"])
    lines.extend([" ".join(groups), " ".join(str(len(v)) for v in groups.values()), "Direct"])
    lines.extend(" ".join(map(str, abc)) for group in groups.values() for abc in group)
    return "\n".join(lines) + "\n"


def extract(root, mid, where=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", mid):
        raise ValueError("Invalid ID")
    if where is None:
        with closing(
            sqlite3.connect((root / "alexandria.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            where = db.execute("SELECT shard,ordinal FROM material WHERE id=?", (mid,)).fetchone()
    if not where:
        raise ValueError("Unknown material")
    shard, ordinal = where
    manifest = json.loads(MANIFEST.read_text())
    if not 0 <= shard < len(manifest) or not 0 <= ordinal < manifest[shard]["rows"]:
        raise ValueError("Unknown source position")
    source = manifest[shard]
    path = root / source["file"]
    if not path.exists():
        root.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(BASE + source["file"], timeout=180) as r, tmp.open("wb") as w:
            shutil.copyfileobj(r, w)
        if digest(tmp) != source["sha256"]:
            raise ValueError("Download failed verification")
        tmp.replace(path)
    if digest(path) != source["sha256"]:
        raise ValueError("Archive failed verification")
    with bz2.open(path) as f:
        for i, entry in enumerate(entries(f)):
            if i == ordinal:
                if entry["data"]["mat_id"] != mid:
                    raise ValueError("ID mismatch at source position")
                return entry
    raise ValueError("Truncated source")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mid")
    p.add_argument("--position", type=int, nargs=2, metavar=("SHARD", "ROW"))
    args = p.parse_args()
    row = extract(args.root, args.mid, args.position)
    print(poscar(row), end="")

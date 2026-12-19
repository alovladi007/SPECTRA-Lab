"""Geometric check for cross-source links. Cache only requested structures."""

from __future__ import annotations

import argparse
import bz2
import json
import shutil
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.core.structure_matcher import StructureMatcher

from research.alexandria import BASE, MANIFEST, digest, entries
from research.sources import ATLAS, structures


def extract(args):
    root, j, wanted, *destination = args
    cache = (destination[0] if destination else root) / "selected"
    cache.mkdir(exist_ok=True)
    dest = cache / f"{j:05}.json"
    if dest.exists():
        current = json.loads(dest.read_text())
        if current.keys() == set(wanted):
            return current
    meta = json.loads(MANIFEST.read_text())[j]
    with tempfile.TemporaryDirectory(dir=root) as work:
        path = root / "pbe" / meta["file"]
        if not path.exists():
            path = Path(work) / meta["file"]
            for attempt in range(3):
                try:
                    with (
                        urllib.request.urlopen(BASE + meta["file"], timeout=180) as src,
                        path.open("wb") as out,
                    ):
                        shutil.copyfileobj(src, out, 1 << 20)
                    break
                except OSError:
                    if attempt == 2:
                        raise
        if digest(path) != meta["sha256"]:
            raise ValueError(f"Archive changed: {path.name}")
        hits = {}
        with bz2.open(path) as raw:
            for i, entry in enumerate(entries(raw)):
                mid = entry["data"]["mat_id"]
                if mid in wanted:
                    if wanted[mid] != i:
                        raise ValueError(mid)
                    s = entry["structure"]
                    hits[mid] = dict(
                        lattice=s["lattice"]["matrix"],
                        species=[site["species"][0]["element"] for site in s["sites"]],
                        coords=[site["abc"] for site in s["sites"]],
                    )
        if hits.keys() != set(wanted):
            raise ValueError(f"Incomplete join in shard {j}")
        dest.write_text(json.dumps(hits, allow_nan=False))
        print(j, len(hits), flush=True)
        return hits


def compare(first, second):
    ratio = (second.volume / len(second)) / (first.volume / len(first))
    strict = StructureMatcher(ltol=0.05, stol=0.1, angle_tol=3, scale=False)
    relaxed = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, scale=True)
    if 0.9 <= ratio <= 1.1 and strict.fit(first, second, symmetric=True):
        verdict = "close"
    elif relaxed.fit(first, second, symmetric=True):
        verdict = "loose"
    else:
        verdict = "unresolved"
    return dict(geometry=verdict, volume_ratio=round(ratio, 6))


def main(root, workers):
    links = json.loads((ATLAS / "links.json").read_text())
    by_jid = {r["jid"]: r for r in links}
    all_atoms = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            (root, i, {r["id"]: r["ordinal"] for r in links if r["shard"] == i}) for i in range(58)
        ]
        for result in pool.map(extract, jobs):
            all_atoms.update(result)
    results = {}
    for a in structures(root, "bulk"):
        if a["jid"] not in by_jid:
            continue
        r = by_jid[a["jid"]]
        v = a["atoms"]
        first = Structure(
            v["lattice_mat"], v["elements"], v["coords"], coords_are_cartesian=v["cartesian"]
        )
        second = Structure(**all_atoms[r["id"]])
        results[r["id"]] = compare(first, second)
    if len(results) != len(links):
        raise ValueError("Unresolved IDs")
    print(Counter(r["geometry"] for r in results.values()))
    (ATLAS / "geometry.json").write_text(json.dumps(results, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    main(args.root, args.workers)

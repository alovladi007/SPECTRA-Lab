"""Assemble independent, immutable material shards. Alexandria stays in its existing index."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile
import zlib

from research.alexandria import digest, entries, signature
from research.sources import SOURCES, FIG
from research.structure_samples import normalized_cell

# Only one bulk JARVIS release. The older snapshot is for historical replay.
INPUTS = {
    "bulk": (*SOURCES["bulk"], "JARVIS bulk", "10.6084/m9.figshare.6815699.v11"),
    "2d": (*SOURCES["2d"], "JARVIS 2D", "10.6084/m9.figshare.6815705"),
    "oqmd": (
        FIG + "26790182",
        "3b1f3112ab9c4a9388937b60a802411072574605b0bc48e32876404c7539b85d",
        "OQMD",
        "10.6084/m9.figshare.14206169.v1",
    ),
    "mp": (
        FIG + "26791259",
        "ceea25bf0c471374a0adba1dd2fd923b23446a95e26936fee2e0b6ebd10b188f",
        "Materials Project 2020",
        "10.1063/1.4812323",
    ),
}
CREATE = """
CREATE TABLE material(
 id TEXT PRIMARY KEY, formula TEXT NOT NULL, composition TEXT NOT NULL, system TEXT NOT NULL,
 sg INTEGER, sites INTEGER NOT NULL, gap REAL, hull REAL, formation REAL, method TEXT NOT NULL,
 ordinal INTEGER UNIQUE NOT NULL, cell_digest TEXT NOT NULL
);
CREATE TABLE geometry(ordinal INTEGER PRIMARY KEY, cell BLOB NOT NULL);
CREATE TABLE manifest(data TEXT NOT NULL);
"""
ELEMENTS = set(
    """
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se
Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy
Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf
Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
""".split()
)


class Excluded(ValueError):
    """Disclosed exclusion. Unexpected schema changes must stop ingestion."""


def pack(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def number(value):
    if value in (None, "na", "None"):
        return None
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Unsupported numerical field {value!r}")
    return value


def project(source, row, ordinal):
    atoms = row["atoms"]
    species = [s.strip() for s in atoms["elements"]]
    if not set(species) <= ELEMENTS:
        raise Excluded("unresolved_species")
    counts = Counter(species)
    key = signature(counts)
    if source == "oqmd":
        mid = f"OQMD-{row['_oqmd_entry_id']}"
        formula = re.sub(r"(?<![0-9])1(?![0-9])", "", key)
        sg, method = None, "OQMD DFT"
        gap = number(row["_oqmd_band_gap"])
        formation = number(row["_oqmd_delta_e"])
        hull = number(row["_oqmd_stability"])
    elif source == "mp":
        mid, formula = row["id"], row["pretty_formula"]
        sg = row["spacegroup"]["number"]
        method = "MP GGA+U" if row["is_hubbard"] else "MP GGA"
        gap = number(row["band_gap"])
        formation = number(row["formation_energy_per_atom"])
        hull = number(row["e_above_hull"])
        if key != signature(row["unit_cell_formula"]):
            raise Excluded("composition_mismatch")
    elif source in ("bulk", "2d"):
        mid, formula, method = row["jid"], row["formula"], row["func"]
        sg = int(row["spg_number"])
        gap = number(row["optb88vdw_bandgap"])
        formation = number(row["formation_energy_peratom"])
        hull = number(row["ehull"])
    else:
        raise ValueError("Unrecognized archive")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", mid):
        raise ValueError("Invalid source identifier")
    if sg is not None and (type(sg) is not int or not 1 <= sg <= 230):
        raise Excluded("invalid_space_group")
    try:
        cell = normalized_cell(atoms, species)
    except ValueError as exc:
        raise Excluded("invalid_geometry") from exc
    raw = pack(cell)
    fields = (
        mid,
        formula,
        key,
        "-".join(sorted(counts)),
        sg,
        len(species),
        gap,
        hull,
        formation,
        method,
        ordinal,
        hashlib.sha256(raw).hexdigest(),
    )
    return fields, raw


def populate(db, source, rows):
    db.executescript(CREATE)
    excluded = Counter()
    conflicts = set()
    copies = Counter()
    total = 0
    for ordinal, row in enumerate(rows):
        total += 1
        try:
            fields, raw = project(source, row, ordinal)
        except Excluded as exc:
            excluded[str(exc)] += 1
            continue
        mid = fields[0]
        if mid in conflicts:
            excluded["ambiguous_id"] += 1
            continue
        inserted = db.execute(
            "INSERT INTO material VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING",
            fields,
        )
        if inserted.rowcount == 0:
            old = db.execute("SELECT * FROM material WHERE id=?", (mid,)).fetchone()
            if old[:10] == fields[:10] and old[11] == fields[11]:
                excluded["duplicate"] += 1
                copies[mid] += 1
                continue
            conflicts.add(mid)
            excluded["ambiguous_id"] += 2 + copies[mid]
            excluded["duplicate"] -= copies[mid]
            db.execute("DELETE FROM material WHERE id=?", (mid,))
            db.execute("DELETE FROM geometry WHERE ordinal=?", (old[10],))
            continue
        db.execute("INSERT INTO geometry VALUES (?,?)", (ordinal, zlib.compress(raw, 1)))
    for name, cols in (("family", "composition,sg"), ("systems", "system"), ("screen", "gap,hull")):
        db.execute(f"CREATE INDEX {name} ON material({cols})")
    n, families, gaps, hulls = db.execute(
        "SELECT count(*),count(DISTINCT composition),count(gap),count(hull) FROM material"
    ).fetchone()
    if (
        n == 0
        or n + sum(excluded.values()) != total
        or n != db.execute("SELECT count(*) FROM geometry").fetchone()[0]
    ):
        raise ValueError("Incomplete source accounting")
    url, sha, name, doi = INPUTS[source]
    report = dict(
        schema=1,
        source=source,
        label=name,
        url=url,
        sha256=sha,
        doi=doi,
        raw=total,
        rows=n,
        compositions=families,
        gaps=gaps,
        hulls=hulls,
        excluded={k: v for k, v in excluded.items() if v},
        conflicts=len(conflicts),
    )
    db.execute("INSERT INTO manifest VALUES(?)", (pack(report).decode(),))
    db.commit()
    return report


def archive(source, root, offline):
    url, sha, *_ = INPUTS[source]
    path = root / (source + ".zip")
    if not offline and not path.exists():
        root.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            tmp = Path(temp) / "source"
            with urlopen(url, timeout=240) as incoming, tmp.open("xb") as out:
                shutil.copyfileobj(incoming, out, 1 << 20)
            if digest(tmp) != sha:
                raise ValueError("Archive digest differs for " + source)
            path.hardlink_to(tmp)
    if path.is_symlink() or not path.is_file() or digest(path) != sha:
        raise ValueError("Missing or changed archive for " + source)
    return path


def build(job):
    source, root, dest, offline = job
    archive_path = archive(source, root, offline)
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / (source + ".sqlite")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Use a new output directory to rebuild {path}")
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        tmp = Path(temp) / "shard"
        with closing(sqlite3.connect(tmp)) as db, ZipFile(archive_path) as z:
            # This private file only becomes visible after the integrity check.
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA cache_size=-65536")
            (member,) = z.namelist()
            with z.open(member) as stream:
                report = populate(db, source, entries(stream, "["))
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("Shard integrity check failed")
        path.hardlink_to(tmp)
    print(source, json.dumps(report, sort_keys=True), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("data-local/inputs"))
    parser.add_argument("--output", type=Path, default=Path("data-local/materials"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--source", choices=INPUTS, action="append")
    args = parser.parse_args()
    jobs = [
        (k, args.inputs, args.output, args.offline) for k in dict.fromkeys(args.source or INPUTS)
    ]
    if args.workers == 1:
        for item in jobs:
            build(item)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(build, jobs))

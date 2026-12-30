"""Compile the portable comparison set and complete PBE binary composition envelopes."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from research.alexandria import MANIFEST, digest
from research.materials_lake import INPUTS, pack
from research.sources import ATLAS
from services.analysis.app.research.materials import composition, selection
from services.analysis.app.research.shard import record_digest

SYSTEMS = [
    "Ga-N",
    "As-Ga",
    "C-Si",
    "Ge-Si",
    "O-Si",
    "N-Si",
    "Ga-O",
    "Al-N",
    "Al-O",
    "In-N",
    "In-P",
    "As-In",
    "In-Sb",
    "Al-As",
    "O-Zn",
    "S-Zn",
    "Se-Zn",
    "Te-Zn",
    "Cd-Te",
    "Cd-S",
    "Cd-Se",
    "Pb-S",
    "Mg-O",
    "Cl-Na",
    "O-Ti",
    "Hf-O",
    "Cu-O",
    "O-Sn",
    "Mo-S",
    "S-W",
    "B-N",
    "B-P",
    "Ga-P",
    "Fe-O",
    "Li-Si",
    "Ni-O",
]
EXTRA = [
    "BN",
    "GaP",
    "BP",
    "LiSi",
    "Li2Si",
    "Fe2O3",
    "NiO",
    "CuInSe2",
    "GaSb",
    "SiGe",
    "Bi2Te3",
    "GeTe",
    "SnSe",
    "SnS",
    "MoSe2",
    "WSe2",
    "ZnTe",
    "PbTe",
    "CsPbI3",
    "LiNbO3",
    "MgAl2O4",
]


def database(root, key):
    path = root / ("pbe/alexandria.sqlite" if key == "pbe" else f"materials/{key}.sqlite")
    if (
        key == "pbe"
        and digest(path)
        != json.loads((MANIFEST.parent / "release.json").read_bytes())["database_sha256"]
    ):
        raise ValueError("Incorrect Alexandria release")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def binaries(db):
    # One point per reduced composition, ties resolved using native IDs.
    # The second-lowest polymorph can never lower a linear composition envelope.
    symbols = sorted(set(k for pair in SYSTEMS for k in pair.split("-")))
    selected = symbols + SYSTEMS
    bysystem = {k: [] for k in selected}
    for system, key, mid, formation, reported, n in db.execute(
        f"""
      WITH ranked AS (
        SELECT system,composition,id,formation,hull,
          row_number() OVER (PARTITION BY composition ORDER BY formation,id) AS rn,
          count(*) OVER (PARTITION BY composition) AS n
        FROM material NOT INDEXED
        WHERE formation IS NOT NULL AND system IN ({",".join("?" for _ in selected)})
      )
      SELECT system,composition,id,formation,hull,n FROM ranked WHERE rn=1 ORDER BY composition
    """,
        selected,
    ):
        bysystem[system].append([key, mid, formation, reported, n])
    if not all(bysystem.values()) or any(len(bysystem[e]) != 1 for e in symbols):
        raise ValueError(f"Missing or ambiguous system {[k for k, v in bysystem.items() if not v]}")
    return {
        key: bysystem[a] + bysystem[key] + bysystem[b]
        for key in SYSTEMS
        for a, b in [key.split("-")]
    }


def summary(db, key):
    if key == "pbe":
        pop = json.loads((ATLAS / "population.json").read_bytes())
        return dict(
            source=key,
            label="Alexandria PBE",
            schema=1,
            doi="10.1088/2515-7639/ae6620",
            url="https://alexandria.icams.rub.de/data/pbe/2025.07.02/",
            sha256=pop["manifest_sha256"],
            database_sha256=json.loads((MANIFEST.parent / "release.json").read_bytes())[
                "database_sha256"
            ],
            rows=pop["rows"],
            raw=pop["rows"],
            compositions=pop["composition_count"],
            excluded={},
            conflicts=0,
        )
    (row,) = db.execute("SELECT data FROM manifest")
    report = json.loads(row[0])
    if report["sha256"] != INPUTS[key][1] or report["source"] != key:
        raise ValueError("Wrong shard")
    return {**report, "records_sha256": record_digest(db)}


def build(root):
    library = json.loads((ATLAS / "structures.json").read_bytes())
    selections = dict.fromkeys([r["formula"] for r in library] + EXTRA)
    formulas = {composition(f): f for f in selections}
    samples, sources = [], {}
    with database(root, "pbe") as db:
        series = binaries(db)
    for key in ["pbe", *INPUTS]:
        with database(root, key) as db:
            sources[key] = summary(db, key)
            # MP is a locally prepared mount. Only source-level counts ship.
            if key == "mp":
                continue
            sql = selection(key) + " WHERE composition=? ORDER BY formation IS NULL,formation,id"
            for family in sorted(formulas):
                samples.extend(dict(r, source=key) for r in db.execute(sql, (family,)))
    sources["pbe"]["files"] = [
        [r["file"], r["sha256"], r["rows"]] for r in json.loads(MANIFEST.read_bytes())
    ]
    return dict(
        schema="spectra.materials.v1",
        sources=sources,
        formulas=formulas,
        rows=samples,
        systems=series,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build(args.root)
    encoded = pack(data) + b"\n"
    path = ATLAS / "materials.json"
    if args.check:
        if encoded != path.read_bytes():
            raise ValueError("Catalog changed")
    else:
        path.write_bytes(encoded)
    print("Indexed", sum(s["rows"] for s in data["sources"].values()), "calculations")
    print("Bundled", len(data["rows"]), "examples and", len(data["systems"]), "binary systems")
    print(len(encoded), "bytes", digest(path))

"""Build the portable cell library from two pinned, local structure archives."""

import argparse
import json
import math
from pathlib import Path

from research.alexandria import MANIFEST, digest
from research.extract import extract
from research.sources import ATLAS, structures

# IDs distinguish polymorphs within this curated comparison set.
# fmt: off
JARVIS = (
    1002, 91, 25407, 890, 25100, 8158, 182, 22633, 1174, 8185,
    30, 8169, 39, 7844, 1180, 17700, 1183, 82129, 1186, 1189,
    1372, 8183, 1702, 95483, 96, 8047, 1198, 1195, 7923, 7991,
    23, 7757, 95, 8003, 1192, 7671, 168060, 116, 23862, 152297,
    146946, 9147, 52653, 32, 1216, 10037, 110, 8029, 1237, 8082,
    9176, 9082, 4837, 41, 58349, 9180, 54, 51, 72, 347,
)
# fmt: on


def _cross(a, b):
    return [a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2] for i in range(3)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def normalized_cell(atoms, species):
    """Return fractional row vectors in a right-handed basis without changing site order."""
    lattice = list(atoms["lattice_mat"])
    coords = atoms["coords"]
    if not isinstance(atoms["cartesian"], bool):
        raise ValueError("Unknown coordinate convention")
    if (
        len(lattice) != 3
        or len(coords) != len(species)
        or not species
        or any(len(v) != 3 or not all(map(math.isfinite, v)) for v in lattice + coords)
    ):
        raise ValueError("Invalid cell or site vectors")
    area = [_cross(lattice[i - 2], lattice[i - 1]) for i in range(3)]
    volume = _dot(lattice[0], area[0])
    if not math.isfinite(volume) or abs(volume) < 1e-8:
        raise ValueError("Singular lattice")
    if atoms["cartesian"]:
        coords = [[_dot(p, face) / volume for face in area] for p in coords]
    if volume < 0:
        lattice[0], lattice[1] = lattice[1], lattice[0]
        coords = [[y, x, z] for x, y, z in coords]
    return dict(lattice=lattice, species=species, coords=coords)


def jarvis_record(entry, ordinal):
    atoms = entry["atoms"]
    gap = entry["optb88vdw_bandgap"]
    return dict(
        id=entry["jid"],
        formula=entry["formula"],
        sg=int(entry["spg_number"]),
        method=entry["func"],
        gap=gap if isinstance(gap, (int, float)) and math.isfinite(gap) else None,
        cell=normalized_cell(atoms, atoms["elements"]),
        ordinal=ordinal,
    )


def generate(root):
    manifest = json.loads(MANIFEST.read_text())[18]
    if digest(root / manifest["file"]) != manifest["sha256"]:
        raise ValueError("Alexandria shard 18 changed")
    entry = extract(root, "agm003157600", (18, 57528))
    s = entry["structure"]
    if any(site["species"] != [{"element": "Si", "occu": 1}] for site in s["sites"]):
        raise ValueError("Unexpected occupancy")
    data = entry["data"]
    silicon = dict(
        id=data["mat_id"],
        formula=data["formula"],
        sg=data["spg"],
        method="PBE",
        gap=data["band_gap_ind"],
        cell=dict(
            lattice=s["lattice"]["matrix"],
            species=["Si"] * len(s["sites"]),
            coords=[site["abc"] for site in s["sites"]],
        ),
        ordinal=57528,
    )
    selected = [f"JVASP-{i}" for i in JARVIS]
    samples = {}
    for ordinal, row in enumerate(structures(root, "bulk")):
        if row["jid"] in selected:
            if row["jid"] in samples:
                raise ValueError("Duplicate structure identifier")
            samples[row["jid"]] = jarvis_record(row, ordinal)
    if set(selected) != set(samples) or len(samples) != len(selected):
        raise ValueError("Incomplete JARVIS sample")
    return [silicon] + [samples[jid] for jid in selected]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, help="Folder with bulk.zip and alexandria_00018.json.bz2"
    )
    parser.add_argument("--output", type=Path, default=ATLAS / "structures.json")
    args = parser.parse_args()
    records = generate(args.root)
    args.output.write_text(json.dumps(records, allow_nan=False, separators=(",", ":")) + "\n")
    print(len(records), "cells", digest(args.output))

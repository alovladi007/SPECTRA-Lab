"""Derive ternary lower hulls from the pinned, local Alexandria PBE index."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import re

import numpy as np
from scipy.spatial import ConvexHull

from research.alexandria import digest
from research.materials_catalog import database, summary
from research.materials_lake import pack
from research.sources import ATLAS

# Canonical index keys and example overall compositions, not assertions that
# these formulas form single stable phases.
SYSTEMS = {
    "Al-Ga-N": "AlGaN2",
    "As-Ga-In": "InGaAs2",
    "Cs-I-Pb": "CsPbI3",
    "Cu-Ga-Se": "CuGaSe2",
    "Cu-In-Se": "CuInSe2",
    "Ge-Sb-Te": "Ge2Sb2Te5",
    "Li-Nb-O": "LiNbO3",
    "N-O-Si": "Si2N2O",
}
ENERGY_TOLERANCE = 1e-9


def subsystems(key):
    elements = key.split("-")
    if len(set(elements)) != 3 or sorted(elements) != elements:
        raise ValueError(f"Invalid ternary key {key}")
    return ["-".join(group) for n in (1, 2, 3) for group in combinations(elements, n)]


def minima(db):
    # One scan, including shared unary and binary edges. Sort only matching
    # rows. Explicit native-ID order breaks exact formation energy ties.
    selected = sorted({key for system in SYSTEMS for key in subsystems(system)})
    db.execute("PRAGMA cache_size=-4096")
    db.execute("PRAGMA temp_store=FILE")
    groups = {key: [] for key in selected}
    rows = db.execute(
        f"""
        SELECT system, composition, id, formation, hull
        FROM material NOT INDEXED
        WHERE system IN ({",".join("?" for _ in selected)})
        ORDER BY system, composition, formation, id
        """,
        selected,
    )
    for system, key, mid, formation, reported in rows:
        if formation is None or not np.isfinite(formation):
            raise ValueError(f"Missing formation energy for {mid}")
        group = groups[system]
        if not group or group[-1][0] != key:
            group.append([key, mid, formation, reported, 1])
        else:
            group[-1][4] += 1
    for key, group in groups.items():
        if not group or ("-" not in key and len(group) != 1):
            raise ValueError(f"Missing or ambiguous subsystem {key}")
    return groups


def fractions(key, elements):
    terms = re.findall(r"([A-Z][a-z]?)([1-9][0-9]*)", key)
    if not terms or "".join(a + b for a, b in terms) != key:
        raise ValueError(f"Invalid reduced composition {key}")
    counts = {element: int(n) for element, n in terms}
    if len(counts) != len(terms) or not counts.keys() <= set(elements):
        raise ValueError(f"Unexpected composition {key}")
    return np.array([counts.get(el, 0) for el in elements]) / sum(counts.values())


def surface(system, rows):
    elements = system.split("-")
    x = np.stack([fractions(row[0], elements) for row in rows])
    energy = np.array([row[2] for row in rows])
    if len(np.unique(x, axis=0)) != len(rows) or not np.all(x.max(axis=0) == 1):
        raise ValueError(f"Duplicate composition or missing elemental endpoint in {system}")
    # Projection into the two independent composition dimensions plus
    # energy. Exclude vertical side faces and the upper envelope.
    hull = ConvexHull(np.column_stack((x[:, 1:], energy)))
    facets = sorted(
        sorted(map(int, simplex))
        for simplex, equation in zip(hull.simplices, hull.equations)
        if equation[2] < -1e-12
    )
    triangles = x[facets]
    area = np.abs(np.linalg.det(triangles))
    if np.min(area) < 1e-12 or abs(area.sum() - 1) > 1e-10:
        raise ValueError(f"Incomplete or degenerate projection for {system}")
    # Every candidate must lie on or above every supporting plane, including
    # omitted compositions. Higher polymorphs are bounded by their minimum.
    planes = np.linalg.solve(triangles, energy[facets][..., None])[..., 0]
    above = energy - np.max(x @ planes.T, axis=1)
    if np.min(above) < -ENERGY_TOLERANCE or np.max(np.abs(above[facets])) > ENERGY_TOLERANCE:
        raise ValueError(f"Invalid lower hull in {system}")
    return facets


def build(root):
    with database(root, "pbe") as db:
        source = summary(db, "pbe")
        groups = minima(db)
    source.update(
        authors="Cavignac et al.",
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        changes="SPECTRA selected and grouped compositions and derived lower convex hulls.",
    )
    systems = {}
    for key, example in SYSTEMS.items():
        rows = [row for sub in subsystems(key) for row in groups[sub]]
        systems[key] = dict(example=example, rows=rows, facets=surface(key, rows))
    return dict(
        schema="spectra.ternary.v1",
        source=source,
        columns=["composition", "id", "formation_eV_atom", "reported_hull_eV_atom", "entries"],
        systems=systems,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    atlas = build(args.root)
    encoded = pack(atlas) + b"\n"
    path = ATLAS / "ternary.json"
    if args.check:
        if encoded != path.read_bytes():
            raise ValueError("Ternary atlas changed")
    else:
        path.write_bytes(encoded)
    for name, data in atlas["systems"].items():
        print(name, len(data["rows"]), "minima,", len(data["facets"]), "lower facets")
    print(len(encoded), "bytes", digest(path))

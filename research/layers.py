"""Build compact layer geometry in a local orthogonal frame with a vacuum cut."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.sources import ATLAS, structures
from research.audit import val


def project(record):
    atoms = record["atoms"]
    a, b, c = np.array(atoms["lattice_mat"])
    z = np.cross(a, b)
    z /= np.linalg.norm(z)
    height = float(c @ z)
    if height < 15 or len(atoms["elements"]) > 24 or not atoms["cartesian"]:
        return None
    # Reject tilted vacuum axes to avoid translating wrapped layers laterally.
    if np.linalg.norm(c - height * z) > 0.002:
        return None
    u = a / np.linalg.norm(a)
    plane = np.array([u, np.cross(z, u)]).T
    lattice = np.array([a, b]) @ plane
    positions = np.array(atoms["coords"])
    f = positions @ plane @ np.linalg.inv(lattice)
    h = (positions @ z) % height
    ordered = np.sort(h)
    gaps = np.diff(ordered, append=ordered[0] + height)
    start = ordered[(np.argmax(gaps) + 1) % len(h)]
    unwrapped = (h - start + 1e-7) % height
    if max(gaps) < 12 or max(unwrapped) > 9:
        return None
    return dict(
        id=record["jid"],
        formula=record["formula"],
        gap=val(record, "optb88vdw_bandgap"),
        lattice=lattice.round(8).tolist(),
        sites=[
            [e, round(float(x % 1), 8), round(float(y % 1), 8), round(float(z0), 8)]
            for e, (x, y), z0 in zip(atoms["elements"], f, unwrapped)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    rows = list(structures(p.parse_args().root, "2d"))
    data = sorted(filter(None, map(project, rows)), key=lambda r: (r["formula"], r["id"]))
    print(len(rows), len(data))
    print([r for r in data if r["id"] in ("JVASP-664", "JVASP-658")])
    (ATLAS / "layers.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    )

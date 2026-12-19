"""Attach only complete paired calculations to balanced reaction tables."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from research.sources import ATLAS
from research.reaction_dft import mesh
from research.recheck import STEPS, density


def read(folder, label, structure, level):
    f = folder / f"{label}-{level}.json"
    if not f.exists():
        return None
    item = json.loads(f.read_text())
    params = item["params"]
    sha = hashlib.sha256(json.dumps([structure, params], sort_keys=True).encode()).hexdigest()
    if item["input_sha256"] != sha or params["mesh"] != mesh(structure, "coarse"):
        raise ValueError("Geometry, k mesh or provenance mismatch for " + label)
    grid = item.get("grid") or params["grid"]
    h = float((abs(np.linalg.det(structure["lattice"])) / np.prod(grid)) ** (1 / 3))
    if level in STEPS and (
        h > STEPS[level] + 1.0e-7 or grid != density(structure, STEPS[level])[0]
    ):
        raise ValueError("Unexpected integration volume")
    return dict(**item, effective_spacing=h)


def run(folder):
    target = ATLAS / "competition.json"
    data = json.loads(target.read_text())
    runs = json.loads((ATLAS / "relax.json").read_text())
    data["calculations"] = {}
    for r in (runs[0], runs[4]):
        label = r["formula"]
        reaction = data["reactions"][label]
        structures = {label: r["nominal"]["structure"]}
        for route in reaction["routes"]:
            route["dft"] = {}
            structures.update({k: data["phases"][k]["initial"] for k in route["fractions"]})
        for level in ("coarse", *STEPS):
            calc = {k: read(folder, k, s, level) for k, s in structures.items()}
            for k, value in calc.items():
                if value:
                    data["calculations"].setdefault(k, {})[level] = value
            for route in reaction["routes"]:
                keys = [label, *route["fractions"]]
                if not all(calc[k] for k in keys):
                    continue
                fields = ("xc", "gpaw", "gpaw_data", "mode", "basis", "smearing_eV", "gamma")
                if len({tuple(calc[k]["params"][f] for f in fields) for k in keys}) != 1:
                    raise ValueError("Mixed energies")
                phases = sum(calc[k]["eV_per_atom"] * w for k, w in route["fractions"].items())
                delta = 1000 * (calc[label]["eV_per_atom"] - phases)
                route["dft"][level] = delta
                print(label, level, round(delta, 4), route["fractions"])
    target.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)

"""Independent reaction-energy check for the two in-depth candidates.

Use matched reciprocal resolution, PAW setup, functional and grid target
on both sides of each balanced reaction. Frozen geometries. A positive
margin means there is a lower-energy competing mixture in this calculation.
"""

import argparse
import json
from pathlib import Path
import numpy as np

from research.electronic import calculation
from research.sources import ATLAS


def mesh(s, level):
    scale = {"coarse": 14.0, "fine": 20.5}[level]
    reciprocal = np.linalg.inv(np.array(s["lattice"]))
    return np.maximum(1, np.rint(scale * np.linalg.norm(reciprocal, axis=0)).astype(int)).tolist()


def run(root, cache, level, selected, publish):
    plan = json.loads((root / "competition.json").read_text())
    path = root / "competition" / "selected"
    rows = json.loads((ATLAS / "relax.json").read_text())
    study = [rows[i] for i in (0, 4)]
    required = {
        k
        for r in study
        for route in plan["reactions"][r["formula"]]["routes"]
        for k in route["fractions"]
    }
    cache.mkdir(exist_ok=True, parents=True)
    output = {}
    for key in selected or sorted(required, key=lambda k: plan["phases"][k]["sites"]):
        if key not in required:
            raise ValueError("Not a phase in either study")
        meta = plan["phases"][key]
        s = json.loads((path / f'{meta["shard"]:05}.json').read_text())[key]
        data = calculation(cache / (key + "-" + level), s, level, mesh(s, level))
        output[key] = data
        print(
            key,
            meta["formula"],
            level,
            data["params"]["mesh"],
            data["eV_per_atom"],
            data["max_force"],
            flush=True,
        )
    if publish:
        if output.keys() != required:
            raise ValueError("Require all references")
        for r in study:
            key = r["formula"]
            s = r["nominal"]["structure"]
            candidate = calculation(cache / (key + "-" + level), s, level, mesh(s, level))
            for route in plan["reactions"][key]["routes"]:
                energy = sum(output[k]["eV_per_atom"] * f for k, f in route["fractions"].items())
                diff = 1000 * (candidate["eV_per_atom"] - energy)
                print(key, level, round(diff, 4), route["fractions"], flush=True)
        file = cache / "reference_dft.json"
        results = json.loads(file.read_bytes()) if level == "fine" and file.exists() else {}
        results[level] = output
        file.write_text(json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--level", default="coarse", choices=["coarse", "fine"])
    p.add_argument("--phases", nargs="+")
    p.add_argument("--publish", action="store_true")
    a = p.parse_args()
    run(a.root, a.cache, a.level, a.phases, a.publish)

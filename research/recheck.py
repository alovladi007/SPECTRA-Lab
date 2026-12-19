"""Test a frozen reaction with controlled effective grid spacing at fixed k meshes.

The default h can produce substantially different grid volumes for skew cells.
This independent check fixes the k meshes, PAW setups and geometries while
increasing the real-space integration resolution for every energy term.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import numpy as np
from ase import Atoms
from research.reaction_dft import mesh
from research.sources import ATLAS


def density(s, step=0.18):
    a = np.array(s["lattice"])
    lengths = np.linalg.norm(a, axis=1)
    # Match planes when all three reciprocal vector lengths coincide.
    # In particular the face-centred GeSe2 cell has unequal direct lengths
    # but equal distances between parallel lattice planes.
    normals = np.linalg.norm(np.linalg.inv(a), axis=0)
    if np.allclose(normals, normals[0], rtol=1e-5):
        lengths = 1 / normals
    volume = abs(np.linalg.det(a))
    grid = 4 * np.ceil(lengths * (volume / np.prod(lengths)) ** (1 / 3) / (step * 4)).astype(int)
    return grid.tolist(), float((volume / np.prod(grid)) ** (1 / 3))


STEPS = {"adjusted": 0.18, "tight": 0.14}


def energy(folder, key, s, level="adjusted"):
    from gpaw import GPAW, FermiDirac

    g, h = density(s, STEPS[level])
    params = dict(
        gpaw=version("gpaw"),
        gpaw_data=version("gpaw-data"),
        xc="PBE",
        mode="lcao",
        basis="dzp",
        mesh=mesh(s, "coarse"),
        gamma=True,
        smearing_eV=0.05,
        grid=g,
        effective_spacing=h,
    )
    sha = hashlib.sha256(json.dumps([s, params], sort_keys=True).encode()).hexdigest()
    path = folder / (f"{key}-{level}.json")
    if path.exists():
        result = json.loads(path.read_text())
        if result["input_sha256"] != sha:
            raise ValueError("Unexpected cache fingerprint")
        return result
    cell = Atoms(s["species"], cell=s["lattice"], scaled_positions=s["coords"], pbc=True)
    cell.calc = GPAW(
        mode="lcao",
        basis="dzp",
        gpts=g,
        kpts={"size": params["mesh"], "gamma": True},
        xc="PBE",
        occupations=FermiDirac(0.05),
        spinpol=False,
        symmetry={"tolerance": 1e-5},
        maxiter=100,
        txt=str(path.with_suffix(".txt")),
    )
    value = cell.get_potential_energy() / len(cell)
    result = dict(
        input_sha256=sha,
        params=params,
        eV_per_atom=float(value),
        iterations=cell.calc.get_number_of_iterations(),
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    tmp.replace(path)
    return result


def run(root, folder, keys, level="adjusted"):
    folder.mkdir(exist_ok=True, parents=True)
    plan = json.loads((root / "competition.json").read_text())
    runs = json.loads((ATLAS / "relax.json").read_text())
    candidates = {r["formula"]: r["nominal"]["structure"] for r in runs if r["consistent"]}
    for key in keys:
        if key in candidates:
            s = candidates[key]
        else:
            j = plan["phases"][key]["shard"]
            s = json.loads((root / "competition" / "selected" / f"{j:05}.json").read_text())[key]
        data = energy(folder, key, s, level)
        print(key, data["params"]["grid"], data["eV_per_atom"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--level", choices=list(STEPS), default="adjusted")
    a = p.parse_args()
    run(a.root, a.cache, a.keys, a.level)

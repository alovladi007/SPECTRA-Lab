"""Independent fixed-cell internal-coordinate relaxation at Gamma for the lead.

A Gamma-only ionic relaxation is a sensitivity test. It cannot establish the
minimum at converged k spacing, the ground state or a stable bulk phase.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.dft.bandgap import bandgap
from ase.optimize import BFGS
from gpaw import GPAW, FermiDirac

from research.sources import ATLAS


def run(root, steps):
    row = json.loads((ATLAS / "relax.json").read_text())[0]
    s = row["nominal"]["structure"]
    root.mkdir(exist_ok=True, parents=True)
    target = root / "trajectory.json"
    params = dict(
        method="GPAW PAW-PBE LCAO DZP",
        gpaw=version("gpaw"),
        paw=version("gpaw-data"),
        h=0.22,
        mesh=[1, 1, 1],
        width=0.05,
        force_limit=0.05,
        maxstep=0.10,
    )
    sha = hashlib.sha256(json.dumps([s, params], sort_keys=True).encode()).hexdigest()
    cell = Atoms(s["species"], cell=s["lattice"], scaled_positions=s["coords"], pbc=True)
    origin = cell.positions.copy()
    results = dict(input_sha256=sha, formula=row["formula"], params=params, steps=[])
    if target.exists():
        results = json.loads(target.read_text())
        if results["input_sha256"] != sha:
            raise ValueError("Different geometry or settings in this cache")
        cell.set_scaled_positions(results["steps"][-1]["coords"])
    start = len(results["steps"])
    if start and (results["steps"][-1]["converged"] or start - 1 >= steps):
        return
    if start:
        results.setdefault("restart_after", []).append(start - 1)
    cell.calc = GPAW(
        mode="lcao",
        basis="dzp",
        h=0.22,
        kpts=(1, 1, 1),
        xc="PBE",
        occupations=FermiDirac(0.05),
        spinpol=False,
        maxiter=100,
        symmetry="off",
        txt=str(root / f"gamma-{start}.txt"),
    )
    opt = BFGS(cell, maxstep=params["maxstep"], logfile=None)
    for done in opt.irun(fmax=params["force_limit"], steps=max(0, steps - max(0, start - 1))):
        if start and opt.nsteps == 0:
            continue
        f = cell.get_forces()
        gap = float(bandgap(cell.calc)[0])
        value = dict(
            energy=float(cell.get_potential_energy() / len(cell)),
            gap=gap,
            max_force=float(np.max(np.linalg.norm(f, axis=1))),
            max_displacement=float(np.max(np.linalg.norm(cell.positions - origin, axis=1))),
            coords=cell.get_scaled_positions(wrap=False).tolist(),
            converged=bool(done),
            scf=cell.calc.get_number_of_iterations(),
        )
        print(
            len(results["steps"]),
            value["energy"],
            value["max_force"],
            value["gap"],
            done,
            flush=True,
        )
        results["steps"].append(value)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n")
        tmp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--steps", type=int, default=18)
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    run(args.root, args.steps)
    if args.export:
        (ATLAS / "trajectory.json").write_bytes((args.root / "trajectory.json").read_bytes())

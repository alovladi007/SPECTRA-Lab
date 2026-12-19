"""Test the first 12 substitution hypotheses under two CHGNet relaxation starts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from ase import Atoms, units
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from chgnet.model.dynamics import CHGNetCalculator
from chgnet.model.model import CHGNet
from pymatgen.core import Structure
from pymatgen.core.structure_matcher import StructureMatcher

from research.alexandria import signature
from research.sources import ATLAS


def relax(calc, source, r, perturb):
    old, new = r["substitution"]
    symbols = [new if e == old else e for e in source["species"]]
    if signature(Counter(symbols)) != r["composition"]:
        raise ValueError("Substitution did not reproduce the expected composition")
    cell = Atoms(symbols, cell=source["lattice"], scaled_positions=source["coords"], pbc=True)
    volume = cell.get_volume()
    if perturb:
        cell.set_cell(cell.cell * 1.02, scale_atoms=True)
        cell.rattle(stdev=0.04, seed=391)
    cell.calc = calc
    initial = float(cell.get_potential_energy() / len(cell))
    run = FIRE(FrechetCellFilter(cell), logfile=None, maxstep=0.12)
    stopped = run.run(fmax=0.035, steps=250)
    energy = float(cell.get_potential_energy() / len(cell))
    peak = np.linalg.norm(cell.get_forces(), axis=1).max()
    stress = max(abs(cell.get_stress())) / units.GPa
    return dict(
        converged=bool(stopped),
        steps=run.nsteps,
        peak_force=float(peak),
        peak_stress_GPa=float(stress),
        volume_ratio=cell.get_volume() / volume,
        drop_eV=initial - energy,
        energy_eV=energy,
        structure=dict(
            lattice=cell.cell.tolist(), species=symbols, coords=cell.get_scaled_positions().tolist()
        ),
    )


def run(root, limit):
    torch.set_num_threads(1)
    torch.manual_seed(382)
    model = CHGNet.load(model_name="0.3.0", use_device="cpu", verbose=False)
    calc = CHGNetCalculator(model=model, use_device="cpu", on_isolated_atoms="error")
    proposals = json.loads((ATLAS / "proposals.json").read_text())["shortlist"][:limit]
    results = []
    for i, r in enumerate(proposals):
        path = root / "parents/selected" / f'{r["shard"]:05}.json'
        if not path.exists():
            print("Missing parent", r["parent"])
            continue
        seed = json.loads(path.read_text())[r["parent"]]
        cache = root / ("relax-" + r["parent"] + "-" + r["composition"] + ".json")
        if not cache.exists():
            a, b = [relax(calc, seed, r, v) for v in [False, True]]
            same = StructureMatcher(ltol=0.05, stol=0.1, angle_tol=3, scale=False).fit(
                Structure(**a["structure"]), Structure(**b["structure"]), symmetric=True
            )
            diff = abs(a["energy_eV"] - b["energy_eV"])
            consistent = (
                same
                and diff <= 0.005
                and all(
                    v["converged"] and v["peak_force"] <= 0.05 and v["peak_stress_GPa"] <= 0.5
                    for v in (a, b)
                )
            )
            result = dict(
                rank=i + 1,
                formula=r["formula"],
                parent=r["parent"],
                initial=seed,
                nominal=a,
                disturbed=b,
                matched=bool(same),
                difference_eV=diff,
                consistent=bool(consistent),
            )
            cache.write_text(json.dumps(result, allow_nan=False))
        d = json.loads(cache.read_text())
        print(d["rank"], d["formula"], d["consistent"], d["difference_eV"], flush=True)
        results.append(d)
    if len(results) == limit:
        (ATLAS / "relax.json").write_text(
            json.dumps(results, separators=(",", ":"), allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--limit", type=int, default=12)
    args = p.parse_args()
    run(args.root, args.limit)

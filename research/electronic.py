"""Single-point, nonmagnetic PAW-PBE checks of predicted and parent structures.

These calculations deliberately retain the given geometry. Record the largest
residual force as a warning about the mismatch between the two energy surfaces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.dft.bandgap import bandgap

from research.sources import ATLAS

LEVELS = {"coarse": (0.22, [2, 2, 1]), "fine": (0.18, [3, 3, 1]), "dense": (0.18, [6, 6, 2])}


def calculation(path, s, level, custom_mesh=None):
    import gpaw
    from gpaw import GPAW, FermiDirac
    from importlib.metadata import version

    h, mesh = LEVELS[level]
    if custom_mesh is not None:
        mesh = custom_mesh
    params = dict(
        gpaw=gpaw.__version__,
        gpaw_data=version("gpaw-data"),
        xc="PBE",
        mode="lcao",
        basis="dzp",
        spacing=h,
        mesh=mesh,
        gamma=True,
        smearing_eV=0.05,
    )
    sha = hashlib.sha256(json.dumps([s, params], sort_keys=True).encode()).hexdigest()
    file = path.with_suffix(".json")
    if file.is_file():
        data = json.loads(file.read_text())
        if data["input_sha256"] != sha:
            raise ValueError("Fingerprint mismatch. Use a fresh cache for a different calculation.")
        return data
    cell = Atoms(s["species"], cell=s["lattice"], scaled_positions=s["coords"], pbc=True)
    calc = GPAW(
        mode="lcao",
        basis="dzp",
        h=h,
        kpts={"size": mesh, "gamma": True},
        xc="PBE",
        occupations=FermiDirac(0.05),
        spinpol=False,
        symmetry={"tolerance": 1e-5},
        maxiter=100,
        txt=str(path.with_suffix(".txt")),
    )
    cell.calc = calc
    energy = cell.get_potential_energy()
    forces = cell.get_forces()
    ef = calc.get_fermi_level()
    ibz = calc.get_ibz_k_points()
    gap, lower, upper = bandgap(calc)
    direct, _, _ = bandgap(calc, direct=True)
    # Save the eigenvalues around the Fermi level so the claimed edge separation is inspectable.
    levels = np.array([calc.get_eigenvalues(kpt=k) - ef for k in range(len(ibz))])
    electrons = calc.get_number_of_electrons()
    v = int(electrons // 2)
    edge = levels[:, v - 4 : v + 4]
    data = dict(
        input_sha256=sha,
        params=params,
        iterations=calc.get_number_of_iterations(),
        atoms=len(cell),
        electrons=float(electrons),
        eV_per_atom=energy / len(cell),
        max_force=float(np.linalg.norm(forces, axis=-1).max()),
        fermi_eV=float(ef),
        gap_eV=float(gap),
        direct_eV=float(direct),
        kpoints=ibz.round(8).tolist(),
        valence_k=ibz[lower[1]].tolist() if gap > 0 else None,
        conduction_k=ibz[upper[1]].tolist() if gap > 0 else None,
        edges_eV=edge.round(7).tolist(),
        grid=np.asarray(calc.get_number_of_grid_points()).tolist(),
    )
    file.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    return data


def run(root, ranks, levels):
    rows = json.loads((ATLAS / "relax.json").read_text())
    root.mkdir(exist_ok=True, parents=True)
    output = {}
    for level in levels:
        for rank in ranks:
            row = rows[rank - 1]
            if row["rank"] != rank or not row["consistent"]:
                raise ValueError("Only candidates passing the two-start check are eligible")
            for label, s in [
                (row["formula"], row["nominal"]["structure"]),
                (row["parent"], row["initial"]),
            ]:
                p = root / (label + "-" + level)
                data = calculation(p, s, level)
                print(
                    label,
                    level,
                    data["iterations"],
                    data["gap_eV"],
                    data["direct_eV"],
                    data["max_force"],
                    flush=True,
                )
                output.setdefault(label, {})[level] = data
        tmp = ATLAS / "electronic.json.tmp"
        tmp.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")
        tmp.replace(ATLAS / "electronic.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--ranks", type=int, nargs="+", default=[1])
    p.add_argument("--levels", nargs="+", choices=list(LEVELS), default=["coarse", "fine"])
    args = p.parse_args()
    run(args.root, args.ranks, args.levels)

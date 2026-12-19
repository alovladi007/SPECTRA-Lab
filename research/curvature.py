"""Fixed-cell zone-center force-constant check across two displacement sizes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from chgnet.model.dynamics import CHGNetCalculator
from chgnet.model.model import CHGNet
from scipy.linalg import null_space

from research.sources import ATLAS


def modes(cell, step):
    xyz = cell.positions.copy()
    masses = np.repeat(cell.get_masses(), 3)
    size = len(masses)
    hessian = np.zeros((size, size))
    for k in range(size):
        axis = np.zeros_like(xyz)
        axis.flat[k] = step
        cell.positions = xyz + axis
        plus = cell.get_forces().flatten()
        cell.positions = xyz - axis
        minus = cell.get_forces().flatten()
        hessian[:, k] = (minus - plus) / (2 * step)
    cell.positions = xyz
    asymmetry = np.linalg.norm(hessian - hessian.T) / max(np.linalg.norm(hessian), 1e-12)
    dynamical = (hessian + hessian.T) / 2 / np.sqrt(np.outer(masses, masses))
    translations = np.tile(np.eye(3), (len(cell), 1)) * np.sqrt(masses[:, None])
    Q = null_space(translations.T)
    eigenvalues = np.linalg.eigvalsh(Q.T @ dynamical @ Q)
    # sqrt(eV / angstrom^2 / amu) in rad/s, then cycles/ps
    thz = (
        np.sign(eigenvalues)
        * np.sqrt(abs(eigenvalues) * 1.602176634e-19 / (1e-20 * 1.66053906660e-27))
        / (2 * np.pi * 1e12)
    )
    return dict(
        step=step,
        asymmetry=float(asymmetry),
        lowest_THz=float(thz.min()),
        modes_below_minus_half=int((thz < -0.5).sum()),
        frequencies_THz=thz.round(6).tolist(),
    )


def run(root):
    torch.set_num_threads(1)
    calc = CHGNetCalculator(
        model=CHGNet.load(model_name="0.3.0", use_device="cpu", verbose=False),
        use_device="cpu",
        on_isolated_atoms="error",
    )
    output = {}
    for entry in json.loads((ATLAS / "relax.json").read_text()):
        if not entry["consistent"]:
            continue
        name = entry["formula"]
        s = entry["nominal"]["structure"]
        cell = Atoms(s["species"], cell=s["lattice"], scaled_positions=s["coords"], pbc=True)
        cell.calc = calc
        results = []
        for step in (0.01, 0.02):
            path = root / f"modes-{name}-{step}.json"
            if not path.exists():
                path.write_text(json.dumps(modes(cell, step), allow_nan=False))
            results.append(json.loads(path.read_text()))
            print(name, step, results[-1]["lowest_THz"], flush=True)
        output[name] = results
    (ATLAS / "modes.json").write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)

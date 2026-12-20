"""Force-response Fourier projection on the eight exact 2×2×2 wave vectors.

For a two-period mesh all phases are real. Displacing one copy of each site
measures the response of every copy. Sum those 8 blocks with the appropriate
characters. Only at Gamma are uniform translations projected out.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from scipy.linalg import null_space

from research.sources import ATLAS

BITS = np.array(list(itertools.product((0, 1), repeat=3)))
PHASES = 1 - 2 * ((BITS @ BITS.T) % 2)
FACTOR = np.sqrt(1.602176634e-19 / (1e-20 * 1.66053906660e-27)) / (2 * np.pi * 1e12)


def responses(cell, step):
    n = len(cell)
    full = cell.repeat((2, 2, 2))
    # Reject incompatible ordering rather than silently mixing unit cells.
    shifts = full.positions.reshape((8, n, 3)) - cell.positions[None, :, :]
    if not np.allclose(shifts, (BITS @ cell.cell.array)[:, None, :], atol=1e-8):
        raise ValueError("Unexpected supercell order")
    full.calc = cell.calc
    xyz = full.positions.copy()
    force_constants = np.zeros((8, 3 * n, 3 * n))
    for i in range(3 * n):
        delta = np.zeros_like(xyz)
        delta.flat[i] = step
        full.positions = xyz + delta
        plus = full.get_forces()
        full.positions = xyz - delta
        minus = full.get_forces()
        force_constants[:, :, i] = (minus - plus).reshape((8, -1)) / (2 * step)
    return force_constants


def spectrum(blocks, masses):
    mass = np.repeat(masses, 3)
    translations = np.tile(np.eye(3), (len(masses), 1)) * np.sqrt(mass[:, None])
    results = []
    for q, h in zip(BITS, np.einsum("qr,rij->qij", PHASES, blocks)):
        dyn = (h + h.T) / 2 / np.sqrt(np.outer(mass, mass))
        if not q.any():
            basis = null_space(translations.T)
            dyn = basis.T @ dyn @ basis
        values = np.linalg.eigvalsh(dyn)
        freq = np.sign(values) * np.sqrt(abs(values)) * FACTOR
        results.append(
            dict(
                q=(q / 2).tolist(),
                asymmetry=float(np.linalg.norm(h - h.T) / max(1e-12, np.linalg.norm(h))),
                lowest_THz=float(freq.min()) if freq.size else None,
                imaginary_half=int((freq < -0.5).sum()),
                frequencies_THz=freq.round(5).tolist(),
            )
        )
    return results


def run(root):
    # The force-response and spectrum utilities also work with other ASE calculators.
    import torch
    from chgnet.model.dynamics import CHGNetCalculator
    from chgnet.model.model import CHGNet

    torch.set_num_threads(1)
    calc = CHGNetCalculator(
        model=CHGNet.load(model_name="0.3.0", use_device="cpu", verbose=False),
        use_device="cpu",
        on_isolated_atoms="error",
    )
    out = {}
    for row in json.loads((ATLAS / "relax.json").read_text()):
        if not row["consistent"]:
            continue
        name = row["formula"]
        structure = row["nominal"]["structure"]
        cell = Atoms(
            structure["species"],
            scaled_positions=structure["coords"],
            cell=structure["lattice"],
            pbc=True,
        )
        cell.calc = calc
        key = hashlib.sha256(json.dumps(structure, sort_keys=True).encode()).hexdigest()[:16]
        out[name] = []
        for step in (0.01, 0.02):
            f = root / f"boundary-{name}-{key}-{step}.npy"
            if not f.exists():
                np.save(f, responses(cell, step))
            grid = spectrum(np.load(f, allow_pickle=False), cell.get_masses())
            out[name].append(dict(step=step, grid=grid))
            print(name, step, [round(x["lowest_THz"], 3) for x in grid], flush=True)
    (ATLAS / "boundary.json").write_text(
        json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)

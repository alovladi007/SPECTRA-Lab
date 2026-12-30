"""Refined mesh and cutoff studies and JARVIS reference cells.

All calculations are serial. No raw structure archives or web APIs are
needed beyond the existing released structures.json and silicon geometry.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from research.quantum import (
    ATLAS,
    SMALL,
    PAW_DIGESTS,
    calculate,
    execute,
    engine,
    fingerprint,
    path_data,
    primitive,
    spectrum,
    uniform,
    vibrations,
    verify_paw,
)

# Include 26³ and 28³ to test whether apparent adjacent-step agreement persists.
MESHES = tuple(range(10, 29, 2))
MATCHED = (12, 16, 20, 24, 28)
CUTOFFS = (300, 400, 500)
COMMON_MESH = 12
RECORDS = {
    "JVASP-8158": "1459e59c11ed857e408efcbab509f43851a84c8779d5ac130c01118963c240a4",
    "JVASP-91": "f6abaa1a625d6a41a4fc3a16c815f1bee5abe44f877e934fd3eb2e1249b819b4",
}
REFERENCES = tuple(RECORDS)
REFERENCE_RUNS = ((8, 400), (8, 500), (8, 600), (12, 600), (16, 600))
JARVIS_URL = "https://figshare.com/articles/dataset/jdft_3d-7-7-2018_json/6815699/11"


def run_scf(root, atoms, mesh, cutoff, reference=False):
    name = f"scf-{mesh}-{cutoff}"
    config = dict(mesh=mesh, cutoff_eV=cutoff, **SMALL)

    def ground():
        calc = calculate(atoms, config, root / (name + ".log"))
        if calc.get_number_of_electrons() != 8:
            raise ValueError("Expected eight valence electrons per primitive cell")
        result = dict(
            **config,
            **uniform(calc),
            grid=calc.get_number_of_grid_points().tolist(),
            energy_eV_atom=float(atoms.get_potential_energy() / len(atoms)),
        )
        calc.write(str(root / (name + ".gpw")))
        return result

    inputs = [atoms.cell.tolist(), config]
    if reference:
        inputs.extend([atoms.get_chemical_symbols(), atoms.get_scaled_positions().tolist()])
    result = execute(root, name, inputs, ground)
    values = result["eV"]
    gap = min(row[4] for row in values) - max(row[3] for row in values)
    if gap <= 0:
        raise ArithmeticError("Four fully occupied, separated valence bands are required")
    print(atoms.get_chemical_formula(), mesh, cutoff, result["energy_eV_atom"], gap, flush=True)
    return result


def matched_path(root, atoms, scf, path, *, tag="bands"):
    """Use the same eigensolver settings on every specified path."""
    mesh, cutoff = scf["mesh"], scf["cutoff_eV"]
    name = f"{tag}-{mesh}-{cutoff}"

    def compute():
        from gpaw import GPAW

        filename = root / f"scf-{mesh}-{cutoff}.gpw"
        calc = GPAW(str(filename), txt=None)
        saved = calc.get_atoms()
        if (
            saved.get_chemical_symbols() != atoms.get_chemical_symbols()
            or not np.array_equal(saved.pbc, atoms.pbc)
            or not np.allclose(saved.cell, atoms.cell, rtol=0, atol=1e-8)
            or not np.allclose(saved.positions, atoms.positions, rtol=0, atol=1e-8)
        ):
            raise ValueError("Fixed-density geometry mismatch")
        if abs(calc.get_potential_energy() / 2 - scf["energy_eV_atom"]) > 1e-8:
            raise ValueError("Fixed-density total energy mismatch")
        result = spectrum(
            calc.fixed_density(
                kpts=np.array(path["fractional"]),
                symmetry="off",
                convergence=SMALL["convergence"],
                txt=str(root / (name + ".log")),
            )
        )
        if not np.allclose(result["k"], path["fractional"], atol=1e-8):
            raise ValueError("Unexpected high-symmetry path")
        return result

    return execute(root, name, [scf, path], compute)


def dense_valley(root, atoms, scf, path):
    """Recompute Γ to X, dividing each original interval into eight."""
    gamma, x = path["ticks"][1:3]
    if (gamma["label"], x["label"]) != ("Γ", "X"):
        raise ValueError("Missing Γ–X path")
    first, last = gamma["index"], x["index"]
    k = np.array(path["fractional"][first : last + 1])
    n = (last - first) * 8 + 1
    dense = np.linspace(k[0], k[-1], n)
    if not np.allclose(dense[::8], k, atol=1e-10, rtol=0):
        raise ValueError("Expected nested Γ–X path")
    axis = path["distance_invA"]
    segment = dict(
        ticks=[dict(label="Γ", index=0), dict(label="X", index=n - 1)],
        fractional=dense.tolist(),
        distance_invA=np.linspace(0, axis[last] - axis[first], n).tolist(),
    )
    return dict(
        mesh=scf["mesh"], path=segment, bands=matched_path(root, atoms, scf, segment, tag="valley")
    )


def reference_cell(record):
    """Cubic-symmetrize at source volume, preserving the site order."""
    from ase import Atoms

    if RECORDS.get(record["id"]) != fingerprint(record):
        raise ValueError("Unknown or changed reference geometry")
    cell = record["cell"]
    if (record["sg"], cell["species"]) not in ((216, ["Si", "C"]), (227, ["C", "C"])):
        raise ValueError("Expected cubic SiC or diamond")
    matrix = np.asarray(cell["lattice"])
    volume = np.linalg.det(matrix)
    if volume <= 0:
        raise ValueError("Incompatible orientation")
    fcc = (1 - np.eye(3)) * np.cbrt(4 * volume) / 2
    if not np.allclose(fcc @ fcc.T, matrix @ matrix.T, atol=5e-6, rtol=0):
        raise ValueError("Reference cell metric differs from fcc")
    offsets = np.diff(np.array(cell["coords"]), axis=0)[0] % 1
    position = 0.25 if record["sg"] == 227 else 0.75
    if not np.allclose(offsets, position, atol=3e-6, rtol=0):
        raise ValueError("Unexpected site separation")
    return Atoms(
        cell["species"],
        cell=fcc,
        scaled_positions=[[0, 0, 0], [position] * 3],
        pbc=True,
    )


def reference_study(root, record):
    root = root / record["id"]
    root.mkdir(exist_ok=True, parents=True)
    atoms = reference_cell(record)
    path = path_data(atoms)
    runs = [run_scf(root, atoms, n, e, reference=True) for n, e in REFERENCE_RUNS]
    return dict(
        source=record,
        source_sha256=fingerprint(record),
        source_url=JARVIS_URL,
        attribution="Kamal Choudhary, JARVIS-DFT 3D, v11. Geometry cubic-symmetrized by SPECTRA.",
        license="https://creativecommons.org/licenses/by/4.0/",
        lattice_A=atoms.cell.tolist(),
        coords=atoms.get_scaled_positions().tolist(),
        path=path,
        runs=runs,
        bands=matched_path(root, atoms, runs[-1], path),
    )


def additional_runs(root, atoms):
    root.mkdir(exist_ok=True, parents=True)
    runs = []
    cutoff_study = []
    for mesh in MESHES:
        runs.append(run_scf(root, atoms, mesh, 400))
        if mesh == COMMON_MESH:
            for cutoff in CUTOFFS:
                cutoff_study.append(
                    run_scf(root, atoms, mesh, cutoff) if cutoff != 400 else runs[-1]
                )
    return runs, cutoff_study


def extend(root, atlas):
    """Add the matched checks once, keeping the original 8³ study unchanged."""
    from gpaw import get_libraries

    verify_paw(PAW_DIGESTS)
    if atlas["versions"] != engine():
        raise ValueError("Use the same scientific software versions for all density comparisons")
    atoms = primitive(atlas["source"])
    runs, cutoffs = additional_runs(root, atoms)
    by_mesh = {run["mesh"]: run for run in runs}
    atlas["refinement"] = dict(
        runtime=dict(
            python=platform.python_version(), libxc=get_libraries()["libxc"], paw_sha256=PAW_DIGESTS
        ),
        runs=runs,
        cutoffs=cutoffs,
        paths=[
            dict(mesh=n, bands=matched_path(root, atoms, by_mesh[n], atlas["path"]))
            for n in MATCHED
        ],
        valley=dense_valley(root, atoms, by_mesh[MATCHED[-1]], atlas["path"]),
        thermal=[
            vibrations(
                None,
                atoms,
                atlas["path"],
                row["step_A"],
                reviewed=(atlas["versions"], row["runs"]),
                thermal=True,
            )["thermal"]
            for row in atlas["phonons"]
        ],
    )
    records = json.loads(ATLAS.with_name("structures.json").read_bytes())
    cells = {record["id"]: record for record in records}
    atlas["references"] = [reference_study(root, cells[name]) for name in REFERENCES]
    return atlas


if __name__ == "__main__":
    from research.quantum import write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    baseline = json.loads(ATLAS.read_bytes())
    write(args.output, extend(args.cache, baseline))

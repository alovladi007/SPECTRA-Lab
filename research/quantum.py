"""Rebuild the silicon and comparative reference calculations for the quantum workbench on one CPU.

Use the checked Alexandria Si geometry and two JARVIS reference geometries. A completed run regenerates all
electronic/phonon samples. No server-side job, upload, or GPU is required.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
from importlib.metadata import version
from itertools import islice
from pathlib import Path

import numpy as np

from research.alexandria import BASE, MANIFEST, digest, entries

ATLAS = Path(__file__).resolve().parents[1] / "services/analysis/app/research/atlas/quantum.json"
SHARD, ORDINAL = 18, 57528
SOURCE = json.loads(MANIFEST.read_bytes())[SHARD]
MATERIAL = "agm003157600"
COORDS = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
MASS = 28.085
PAW_DIGESTS = {
    "C": "f0390a34ec9e8a0d98571cab1f1bc3a23215e91c87d9e2b3a3716a997b4cfc4b",
    "Si": "0aa19879151436256932482c79ff59c80b803145982514b8041ed41d84e02d82",
}
# Labels and abscissae use the two-atom fcc primitive, not the conventional cell.
PATH = "LGXWKG"


def original(source):
    """Read the exact row from the verified bzip2 source, retaining its orientation."""
    if digest(source) != SOURCE["sha256"]:
        raise ValueError("Expected Alexandria PBE 2025.07.02 shard 18")
    with bz2.open(source) as raw:
        entry = next(islice(entries(raw), ORDINAL, None))
    data, structure = entry["data"], entry["structure"]
    if data["mat_id"] != MATERIAL or data["spg"] != 227 or data["formula"] != "Si":
        raise ValueError("Source index no longer resolves to the selected silicon cell")
    if any(site["species"] != [{"element": "Si", "occu": 1}] for site in structure["sites"]):
        raise ValueError("Expected fully occupied Si sites")
    if [site["abc"] for site in structure["sites"]] != COORDS:
        raise ValueError("Unexpected silicon basis")
    return dict(
        material=MATERIAL,
        source_url=BASE + SOURCE["file"],
        attribution="Cavignac et al., Alexandria PBE 2025.07.02, doi:10.1088/2515-7639/ae6620",
        license="https://creativecommons.org/licenses/by/4.0/",
        shard=SHARD,
        ordinal=ORDINAL,
        sha256=SOURCE["sha256"],
        lattice_A=structure["lattice"]["matrix"],
        coords=COORDS,
        volume_A3=structure["lattice"]["volume"],
        gap_eV=data["band_gap_ind"],
        direct_eV=data["band_gap_dir"],
    )


def primitive(source):
    """Rotate and cubic-symmetrize the lattice at the reported primitive volume."""
    from ase.build import bulk

    if source["material"] != MATERIAL or source["coords"] != COORDS:
        raise ValueError("Expected the pinned Si basis")
    atoms = bulk("Si", "diamond", a=(4 * source["volume_A3"]) ** (1 / 3))
    matrix = np.array(source["lattice_A"])
    ideal = atoms.cell.array
    if not np.allclose(matrix @ matrix.T, ideal @ ideal.T, atol=1e-7, rtol=0):
        raise ValueError("Input lattice incompatible with diamond silicon")
    if not np.allclose(atoms.get_scaled_positions(), COORDS):
        raise ValueError("Unexpected fcc primitive convention")
    atoms.set_masses([MASS] * 2)
    return atoms


def write(target, value):
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(target)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def path_data(atoms):
    path = atoms.cell.bandpath(PATH, npoints=121)
    distances, marks, labels = path.get_linear_kpoint_axis()
    return dict(
        fractional=path.kpts.tolist(),
        distance_invA=distances.tolist(),
        ticks=[
            dict(index=int(np.argmin(abs(distances - mark))), label="Γ" if name == "G" else name)
            for mark, name in zip(marks, labels, strict=True)
        ],
    )


def engine():
    return {
        name: version(name)
        for name in ("numpy", "scipy", "ase", "gpaw", "gpaw-data", "phonopy", "spglib", "phonors")
    }


def verify_paw(symbols):
    """Check the files found by GPAW, including any GPAW_SETUP_PATH override."""
    from gpaw.setup_data import search_for_file

    for symbol in sorted(set(symbols)):
        _, contents = search_for_file(symbol + ".PBE")
        if hashlib.sha256(contents).hexdigest() != PAW_DIGESTS[symbol]:
            raise ValueError(f"Unexpected {symbol}.PBE PAW setup. Check GPAW_SETUP_PATH.")


def execute(root, name, settings, run):
    """Recover completed runs only when both the input and result fingerprints agree."""
    key = fingerprint(dict(inputs=settings, versions=engine()))
    target = root / (name + ".json")
    if target.exists():
        record = json.loads(target.read_bytes())
        if record["input_sha256"] != key or record["sha256"] != fingerprint(record["result"]):
            raise ValueError(
                f"Different settings or damaged cache at {target}. Use a fresh directory."
            )
        return record["result"]
    print("Calculating", name, flush=True)
    data = run()
    data["input_sha256"] = key
    write(target, dict(input_sha256=key, result=data, sha256=fingerprint(data)))
    return data


def calculate(atoms, config, logfile):
    from gpaw import GPAW, PW, FermiDirac

    calc = GPAW(
        mode=PW(config["cutoff_eV"]),
        xc="PBE",
        kpts={"size": [config["mesh"]] * 3, "gamma": True},
        spinpol=False,
        occupations=FermiDirac(0.01),
        nbands=config["bands"],
        convergence=config["convergence"],
        txt=str(logfile),
    )
    atoms.calc = calc
    atoms.get_potential_energy()
    if not calc.scf.converged:
        raise ArithmeticError("Unconverged GPAW SCF")
    return calc


def spectrum(calc):
    kpoints = calc.get_ibz_k_points()
    levels = np.array([calc.get_eigenvalues(kpt=i)[:8] for i in range(len(kpoints))])
    if not calc.scf.converged or (np.diff(levels, axis=1) < -1e-6).any():
        raise ArithmeticError("Unconverged or unsorted band energies")
    return dict(
        iterations=int(calc.get_number_of_iterations()),
        k=kpoints.round(10).tolist(),
        eV=levels.round(7).tolist(),
    )


def uniform(calc):
    result = spectrum(calc)
    weights = np.array(calc.get_k_point_weights())
    if (weights <= 0).any() or abs(weights.sum() - 1) > 1e-9:
        raise ValueError("Invalid Brillouin zone integration weights")
    return dict(**result, weights=weights.tolist())


SCF = [(4, 200), (4, 300), (4, 400), (6, 400), (8, 400)]
DENSE = 12
SMALL = dict(bands=12, convergence=dict(bands=8, energy=1e-6, eigenstates=1e-8))


def electrons(root, atoms, path):
    runs = []
    for mesh, cutoff in SCF:
        name = f"scf-{mesh}-{cutoff}"
        final = (mesh, cutoff) == SCF[-1]
        config = dict(mesh=mesh, cutoff_eV=cutoff, **SMALL)

        def ground():
            calc = calculate(atoms, config, root / (name + ".log"))
            if calc.get_number_of_electrons() != 8:
                raise ValueError("The selected PAW setup must provide four electrons per atom")
            result = dict(
                **config,
                **uniform(calc),
                grid=calc.get_number_of_grid_points().tolist(),
                energy_eV_atom=float(atoms.get_potential_energy() / len(atoms)),
            )
            if final:
                calc.write(str(root / "silicon.gpw"))
            return result

        runs.append(execute(root, name, [atoms.cell.tolist(), config], ground))

    from gpaw import GPAW

    def fixed(kpts, logfile, labels):
        calc = GPAW(str(root / "silicon.gpw"), txt=None)
        if not np.allclose(calc.get_atoms().cell, atoms.cell) or not np.allclose(
            calc.get_atoms().positions, atoms.positions
        ):
            raise ValueError("Fixed-density geometry mismatch")
        if abs(calc.get_potential_energy() / 2 - runs[-1]["energy_eV_atom"]) > 1e-8:
            raise ValueError("Fixed-density energy mismatch")
        bands = calc.fixed_density(
            kpts=kpts,
            symmetry="off" if labels else {},
            convergence=SMALL["convergence"],
            txt=str(root / logfile),
        )
        if labels:
            points = spectrum(bands)
            if not np.allclose(points["k"], path["fractional"], atol=1e-8):
                raise ValueError("Path no longer agrees with the requested points")
            return points
        return dict(mesh=DENSE, **uniform(bands))

    dispersion = execute(
        root,
        "bands",
        [runs[-1], path],
        lambda: fixed(np.array(path["fractional"]), "bands.log", True),
    )
    density = execute(
        root,
        "dos",
        [runs[-1], DENSE],
        lambda: fixed({"size": [DENSE] * 3, "gamma": True}, "dos.log", False),
    )
    return dict(runs=runs, bands=dispersion, dos=density)


def integrate_thermal(phonon):
    """Test the q integration rule on fixed force constants at the source mass."""
    temperatures = [5, 30, 100, 300, 1200]
    series = []
    for size in (8, 16, 24, 32, 48):
        mesh = phonon.run_mesh([size] * 3, is_gamma_center=False)
        weights = mesh.weights
        modes = mesh.frequencies
        if (
            weights.sum() != size**3
            or not np.isfinite(modes).all()
            or modes.shape != (len(weights), 6)
        ):
            raise ArithmeticError("Invalid integration mesh")
        values = []
        for temperature in temperatures:
            if modes.min() < 0:
                values.append(None)
                continue
            x = 47.992430733662204 * modes / (2 * temperature)
            ratio = np.ones_like(x)
            np.divide(x, np.sinh(x), out=ratio, where=x > 0)
            heat = 8.31446261815324 / 2 * np.average((ratio**2).sum(axis=1), weights=weights)
            values.append(float(heat))
        series.append(
            dict(mesh=size, points=len(weights), minimum_THz=float(modes.min()), heat_J_molK=values)
        )
    return dict(temperature_K=temperatures, runs=series)


def vibrations(root, atoms, path, distance, *, reviewed=None, thermal=False):
    """Paired direct force calculations followed by symmetry expansion in Phonopy."""
    from ase import Atoms
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    cell = PhonopyAtoms(
        symbols=["Si", "Si"],
        cell=atoms.cell.array,
        scaled_positions=COORDS,
        masses=[MASS, MASS],
    )
    phonon = Phonopy(cell, supercell_matrix=[2, 2, 2], primitive_matrix=np.eye(3))
    phonon.generate_displacements(distance=distance, is_plusminus=True)
    vectors = np.array(phonon.displacements)
    if vectors.shape != (2, 4) or not np.allclose(vectors[0], -vectors[1]):
        raise ValueError("The expected silicon pair of opposite displacements was not produced")
    config = dict(
        mesh=2,
        cutoff_eV=300,
        bands=40,
        convergence=dict(energy=1e-7, density=1e-5, eigenstates=1e-8),
    )
    runs = []
    for i, geometry in enumerate(phonon.supercells_with_displacements):
        displaced = Atoms("Si16", cell=geometry.cell, positions=geometry.positions, pbc=True)
        name = f"forces-{distance:.3f}-{i}"

        def forces():
            calc = calculate(displaced, config, root / (name + ".log"))
            f = displaced.get_forces()
            return dict(
                iterations=int(calc.get_number_of_iterations()),
                energy_eV=float(displaced.get_potential_energy()),
                forces_eV_A=f.tolist(),
                net_force_eV_A=float(np.linalg.norm(f.sum(axis=0))),
            )

        settings = [displaced.cell.tolist(), displaced.positions.tolist(), config]
        if reviewed is None:
            runs.append(execute(root, name, settings, forces))
        else:
            versions, measurements = reviewed
            record = measurements[i]
            if fingerprint(dict(inputs=settings, versions=versions)) != record["input_sha256"]:
                raise ValueError(f"Force metadata do not match {name}")
            runs.append(record)

    measured = np.array([run["forces_eV_A"] for run in runs])
    if measured.shape != (2, 16, 3) or not np.isfinite(measured).all():
        raise ValueError("Expected two finite 16-atom force arrays")
    phonon.forces = measured - measured.mean(axis=1, keepdims=True)
    phonon.produce_force_constants(fc_calculator="traditional", show_drift=False)
    phonon.symmetrize_force_constants(level=2, show_drift=False)
    values = phonon.run_qpoints(path["fractional"]).frequencies
    if values.shape != (len(path["fractional"]), 6) or not np.isfinite(values).all():
        raise ArithmeticError("Six finite frequencies expected for each point on this path")
    # A half-shift excludes the exact Gamma translations. The shifted fcc
    # primitive mesh permits time reversal but not the full point group.
    mesh = phonon.run_mesh([16] * 3, is_gamma_center=False)
    if int(mesh.weights.sum()) != 16**3 or not np.isfinite(mesh.frequencies).all():
        raise ArithmeticError("Incorrect vibrational density mesh")
    return dict(
        **config,
        mass_u=MASS,
        dos=dict(
            mesh=16,
            q=mesh.qpoints.round(10).tolist(),
            weights=(mesh.weights / mesh.weights.sum()).tolist(),
            frequencies_THz=mesh.frequencies.round(7).tolist(),
        ),
        supercell=[2, 2, 2],
        step_A=distance,
        displacements=vectors.tolist(),
        runs=runs,
        frequencies_THz=values.round(7).tolist(),
        **(dict(thermal=integrate_thermal(phonon)) if thermal else {}),
    )


def replay_forces(atlas):
    """Reconstruct released modes using only saved forces, ASE and Phonopy."""
    cell = primitive(atlas["source"])
    profiles = atlas.get("refinement", {}).get("thermal")
    for index, study in enumerate(atlas["phonons"]):
        rebuilt = vibrations(
            None,
            cell,
            atlas["path"],
            study["step_A"],
            reviewed=(atlas["versions"], study["runs"]),
            thermal=profiles is not None,
        )
        if profiles is not None:
            expected = profiles[index]
            actual = rebuilt["thermal"]
            if expected["temperature_K"] != actual["temperature_K"]:
                raise ValueError("Inconsistent benchmark temperatures")
            for a, b in zip(expected["runs"], actual["runs"], strict=True):
                for key in ("mesh", "points", "minimum_THz", "heat_J_molK"):
                    np.testing.assert_allclose(a[key], b[key], atol=1e-6, rtol=0)
        for expected, actual in ((study, rebuilt), (study["dos"], rebuilt["dos"])):
            np.testing.assert_allclose(
                actual["frequencies_THz"], expected["frequencies_THz"], atol=1e-5, rtol=0
            )
        for field in ("q", "weights"):
            np.testing.assert_allclose(rebuilt["dos"][field], study["dos"][field], atol=1e-10)
        print("Verified displacement pair", study["step_A"], "Å")


def run(root, source, output, *, baseline_only=False):
    root.mkdir(parents=True, exist_ok=True)
    verify_paw(["Si"] if baseline_only else PAW_DIGESTS)
    record = original(source) if source else json.loads(ATLAS.read_bytes())["source"]
    atoms = primitive(record)
    path = path_data(atoms)
    data = dict(
        schema="spectra-si-1",
        versions=engine(),
        source=record,
        lattice_A=atoms.cell.tolist(),
        method="GPAW PAW-PBE plane waves, nonmagnetic, 0.01 eV Fermi smearing, Gamma-centered",
        path=path,
        electronic=electrons(root, atoms, path),
        phonons=[vibrations(root, atoms, path, distance) for distance in (0.01, 0.02)],
    )
    if not baseline_only:
        from research.quantum_refine import extend

        extend(root, data)
    write(output, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--source", type=Path, help="Verified Alexandria shard 18, else use atlas geometry"
    )
    cli.add_argument(
        "--baseline-only",
        action="store_true",
        help="Rebuild just the original silicon study through the 8³ density",
    )
    args = cli.parse_args()
    run(args.cache, args.source, args.output, baseline_only=args.baseline_only)

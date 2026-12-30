"""Follow-up GPAW calculations for the pinned JVASP-91 diamond cell.

The study is separate from the released atlas. The original failed comparisons
remain part of the report. Run on a single CPU with the quantum environment.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from research.quantum import (
    ATLAS,
    PAW_DIGESTS,
    SMALL,
    engine,
    fingerprint,
    path_data,
    verify_paw,
    write,
)
from research.quantum_refine import REFERENCE_RUNS, RECORDS, matched_path, reference_cell, run_scf

ID = "JVASP-91"
REFERENCE_SHA256 = "faff3d8b1e7eda3b7bf739fb4ee770dbd08593e9ffb4cc4430a1a80561c5d3ac"
RELEASE = Path(__file__).resolve().parent / "diamond"
TOLERANCE = 5.0
# The original follow-up varies one parameter at a time. The second stage
# closes the 20³/24³ by 600/700 eV grid, prioritizing the final 24³ setting.
RUNS = ((8, 700), (20, 600), (24, 600), (24, 700), (20, 700))
PATH_MESHES = (20, 24)


def baseline():
    atlas = json.loads(ATLAS.read_bytes())
    (ref,) = [r for r in atlas["references"] if r["source"]["id"] == ID]
    sources = json.loads(ATLAS.with_name("structures.json").read_bytes())
    (source,) = [r for r in sources if r["id"] == ID]
    if (
        fingerprint(source) != RECORDS[ID]
        or ref["source"] != source
        or ref["source_sha256"] != RECORDS[ID]
    ):
        raise ValueError("Changed JARVIS-91 reference structure")
    if fingerprint(ref) != REFERENCE_SHA256:
        raise ValueError("The released diamond reference and spectra must remain unchanged")
    return ref, atlas["versions"], atlas["refinement"]["runtime"]


def header(ref, versions, runtime):
    return dict(
        schema="spectra.diamond.spectra.v1",
        source_id=ID,
        source_sha256=RECORDS[ID],
        reference_sha256=REFERENCE_SHA256,
        source=ref["source"],
        lattice_A=ref["lattice_A"],
        coords=ref["coords"],
        method=dict(
            functional="PBE",
            basis="PAW plane waves",
            spin_polarized=False,
            fermi_dirac_eV=0.01,
            gamma_centered=True,
            occupied_bands=4,
            stored_bands=8,
            path_symmetry="off",
        ),
        versions=versions,
        runtime=runtime,
        attribution=ref["attribution"],
        license=ref["license"],
        source_url=ref["source_url"],
        path=ref["path"],
        path_sha256=fingerprint(ref["path"]),
    )


def calculate(cache, output):
    from gpaw import get_libraries

    ref, versions, runtime = baseline()
    verify_paw(["C"])
    current = dict(
        python=platform.python_version(), libxc=get_libraries()["libxc"], paw_sha256=PAW_DIGESTS
    )
    if versions != engine() or current != runtime:
        raise ValueError("Use the software versions and Libxc from the released study")
    atoms = reference_cell(ref["source"])
    path = path_data(atoms)
    if atoms.cell.tolist() != ref["lattice_A"] or path != ref["path"]:
        raise ValueError("Reference lattice or path changed")
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    packet = dict(**header(ref, versions, runtime), runs=[], paths=[])
    for mesh, cutoff in RUNS:
        scf = run_scf(cache, atoms, mesh, cutoff, reference=True)
        packet["runs"].append(scf)
        if mesh in PATH_MESHES:
            bands = matched_path(cache, atoms, scf, path)
            packet["paths"].append(dict(mesh=mesh, cutoff_eV=cutoff, bands=bands))
    # Repeat the original 12³ point in our own cache to obtain its density.
    # This provides a matched 12→16 path comparison without editing or
    # requiring the original study's GPAW checkpoints.
    control = run_scf(cache, atoms, 12, 600, reference=True)
    packet["control"] = dict(scf=control, bands=matched_path(cache, atoms, control, path))
    summary = analyze(packet)
    write(output / "spectra.json", packet)
    write(output / "summary.json", summary)


def edges(row):
    k, e = np.asarray(row["k"]), np.asarray(row["eV"])
    if (
        not len(k)
        or k.shape != (len(k), 3)
        or e.shape != (len(k), 8)
        or not np.isfinite(k).all()
        or not np.isfinite(e).all()
        or np.any(np.diff(e, axis=1) < -1e-6)
        or row["iterations"] <= 0
    ):
        raise ValueError("Invalid k points or band values")
    v, c = e[:, 3], e[:, 4]
    if c.min() <= v.max():
        raise ValueError("The four-band occupation assumption failed")
    return dict(
        points=len(k),
        gap_eV=round(float(c.min() - v.max()), 7),
        minimum_direct_eV=round(float((c - v).min()), 7),
        vbm_k=row["k"][int(v.argmax())],
        cbm_k=row["k"][int(c.argmin())],
    )


def ground_state(ref, versions, row):
    mesh, cutoff = row["mesh"], row["cutoff_eV"]
    cfg = dict(mesh=mesh, cutoff_eV=cutoff, **SMALL)
    inputs = [ref["lattice_A"], cfg, ref["source"]["cell"]["species"], ref["coords"]]
    if (
        any(row[key] != value for key, value in cfg.items())
        or fingerprint(dict(inputs=inputs, versions=versions)) != row["input_sha256"]
    ):
        raise ValueError("SCF settings do not match the reference study")
    info = edges(row)
    weights = np.asarray(row["weights"])
    multiplicity = weights * mesh**3
    k = np.asarray(row["k"]) * mesh
    if (
        not np.isfinite(row["energy_eV_atom"])
        or len(row["grid"]) != 3
        or not all(type(n) is int and n > 0 for n in row["grid"])
        or weights.shape != (len(k),)
        or not np.isfinite(weights).all()
        or np.any(np.rint(multiplicity) < 1)
        or abs(weights.sum() - 1) > 1e-9
        or not np.allclose(multiplicity, np.rint(multiplicity), rtol=0, atol=1e-8)
        or not np.allclose(k, np.rint(k), rtol=0, atol=1e-8)
        or len(np.unique(np.rint(k) % mesh, axis=0)) != len(k)
        or not np.any(np.all(k == 0.0, axis=1))
    ):
        raise ValueError("Invalid SCF energy, mesh or integration weights")
    return dict(mesh=mesh, cutoff_eV=cutoff, energy_eV_atom=row["energy_eV_atom"], **info)


def change(previous, current):
    same_mesh = previous["mesh"] == current["mesh"]
    if same_mesh == (previous["cutoff_eV"] == current["cutoff_eV"]):
        raise ValueError("Change exactly one control at a time")
    axis = "cutoff_eV" if same_mesh else "mesh"
    de = 1000 * (current["energy_eV_atom"] - previous["energy_eV_atom"])
    dg = 1000 * (current["gap_eV"] - previous["gap_eV"])
    return dict(
        axis=axis,
        start=previous[axis],
        end=current[axis],
        delta_meV_atom=round(de, 9),
        delta_gap_meV=round(dg, 4),
        within=abs(de) <= TOLERANCE and abs(dg) <= TOLERANCE,
    )


def path_study(ref, versions, pairs):
    path = ref["path"]
    history = []
    previous = None
    for scf, row in pairs:
        key = fingerprint(dict(inputs=[scf, path], versions=versions))
        info = edges(row)
        if (
            row["input_sha256"] != key
            or info["points"] != 121
            or not np.allclose(row["k"], path["fractional"], atol=1e-9, rtol=0)
        ):
            raise ValueError("Fixed-density comparison requires an identical 121-point path")
        e = np.array(row["eV"])
        gamma = np.linalg.norm(scf["k"], axis=1).argmin()
        for tick in path["ticks"]:
            if tick["label"] == "Γ" and not np.allclose(
                e[tick["index"]], scf["eV"][gamma], atol=1e-3, rtol=0
            ):
                raise ValueError("Γ eigenvalues disagree with source SCF")
        aligned = e - e[:, 3].max()
        info["mesh"] = scf["mesh"]
        info["cbm_index"] = int(e[:, 4].argmin())
        info["uniform_minus_path_meV"] = round((edges(scf)["gap_eV"] - info["gap_eV"]) * 1000, 4)
        if previous is not None:
            shifts = (aligned - previous) * 1000
            point, band = np.unravel_index(abs(shifts).argmax(), shifts.shape)
            info["largest_aligned_shift"] = dict(
                k_index=int(point),
                k=row["k"][point],
                band_number=int(band) + 1,
                signed_meV=round(float(shifts[point, band]), 4),
            )
            info["delta_gap_meV"] = round((info["gap_eV"] - history[-1]["gap_eV"]) * 1000, 4)
            info["max_aligned_shift_meV"] = round(float(abs(shifts).max()), 4)
            info["rms_aligned_shift_meV"] = round(float(np.sqrt(np.mean(shifts**2))), 6)
        previous = aligned
        history.append(info)
    return history


def paired_study(ref, versions, states, pairs):
    """Compare all four rectangle edges, keeping the historical sweeps separate."""
    lookup = {(s["mesh"], s["cutoff_eV"]): s for s in states}

    def compare(a, b):
        step = change(lookup[a], lookup[b])
        matched = path_study(ref, versions, [pairs[a], pairs[b]])[-1]
        return dict(
            **step,
            delta_path_gap_meV=matched["delta_gap_meV"],
            largest_aligned_shift=matched["largest_aligned_shift"],
            max_aligned_shift_meV=matched["max_aligned_shift_meV"],
            rms_aligned_shift_meV=matched["rms_aligned_shift_meV"],
        )

    c20 = compare((20, 600), (20, 700))
    c24 = compare((24, 600), (24, 700))
    m600 = compare((20, 600), (24, 600))
    m700 = compare((20, 700), (24, 700))
    return dict(
        cutoff_at_20=c20,
        cutoff_at_24=c24,
        mesh_at_600_eV=m600,
        mesh_at_700_eV=m700,
        cutoff_change_at_24_minus_20={
            field: round(c24[field] - c20[field], places)
            for field, places in (
                ("delta_meV_atom", 9),
                ("delta_gap_meV", 4),
                ("delta_path_gap_meV", 4),
            )
        },
        both_steps_within_at_24_700=bool(c24["within"] and m700["within"]),
    )


def analyze(packet):
    """Replay the combined comparison using NumPy and the frozen spectra only."""
    ref, versions, runtime = baseline()
    if any(packet.get(k) != v for k, v in header(ref, versions, runtime).items()):
        raise ValueError("Changed diamond study provenance")
    runs = ref["runs"] + packet["runs"]
    if tuple((r["mesh"], r["cutoff_eV"]) for r in runs) != REFERENCE_RUNS + RUNS:
        raise ValueError("Missing or reordered SCF calculations")
    states = [ground_state(ref, versions, r) for r in runs]
    cutoffs = sorted((r for r in states if r["mesh"] == 8), key=lambda r: r["cutoff_eV"])
    meshes = sorted((r for r in states if r["cutoff_eV"] == 600), key=lambda r: r["mesh"])
    by_setting = {(r["mesh"], r["cutoff_eV"]): r for r in runs}
    control = packet["control"]["scf"]
    ground_state(ref, versions, control)
    original = by_setting[12, 600]
    if (
        control["input_sha256"] != original["input_sha256"]
        or control["k"] != original["k"]
        or abs(control["energy_eV_atom"] - original["energy_eV_atom"]) > 1e-8
        or not np.allclose(control["eV"], original["eV"], atol=1e-5, rtol=0)
    ):
        raise ValueError("12³ replay differs from the original SCF")
    if tuple((p["mesh"], p["cutoff_eV"]) for p in packet["paths"]) != tuple(
        (mesh, cutoff) for mesh, cutoff in RUNS if mesh in PATH_MESHES
    ):
        raise ValueError("Missing or reordered matched density paths")
    pairs = {
        (12, 600): (control, packet["control"]["bands"]),
        (16, 600): (by_setting[16, 600], ref["bands"]),
    }
    for row in packet["paths"]:
        setting = (row["mesh"], row["cutoff_eV"])
        pairs[setting] = (by_setting[setting], row["bands"])
    return dict(
        schema="spectra.diamond.summary.v1",
        source_id=ID,
        reference_sha256=REFERENCE_SHA256,
        spectra_fingerprint=fingerprint(packet),
        tolerance_meV=TOLERANCE,
        criterion="Both absolute changes must be <= 5 meV for the uniform gap and 5 meV/atom for total energy.",
        uniform=states,
        cutoff_at_8=[change(a, b) for a, b in zip(cutoffs, cutoffs[1:])],
        mesh_at_600_eV=[change(a, b) for a, b in zip(meshes, meshes[1:])],
        matched_paths_at_600_eV=path_study(
            ref, versions, [pairs[n, 600] for n in (12, 16, 20, 24)]
        ),
        matched_paths_at_700_eV=path_study(ref, versions, [pairs[n, 700] for n in (20, 24)]),
        paired=paired_study(ref, versions, states, pairs),
        control_12_reproduced_exactly=control == original,
    )


def verify(folder=RELEASE):
    packet = json.loads((folder / "spectra.json").read_bytes())
    actual = analyze(packet)
    if actual != json.loads((folder / "summary.json").read_bytes()):
        raise ValueError("The diamond summary or raw results changed")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Dedicated GPAW checkpoints for a new run")
    parser.add_argument("--output", type=Path, help="Destination of new results")
    parser.add_argument(
        "--check", nargs="?", const=RELEASE, type=Path, help="Replay stored results"
    )
    args = parser.parse_args()
    if args.check and not (args.cache or args.output):
        print("Verified", verify(args.check)["spectra_fingerprint"])
    elif args.cache and args.output and not args.check:
        calculate(args.cache, args.output)
        print("Verified", verify(args.output)["spectra_fingerprint"])
    else:
        parser.error("Use --check [directory] or both --cache and --output")

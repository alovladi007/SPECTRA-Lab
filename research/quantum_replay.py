"""Independently verify a downloaded quantum calculation against the released atlas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.quantum import ATLAS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(values, expected, message):
    a, b = np.asarray(values), np.asarray(expected)
    require(
        a.shape == b.shape
        and a.dtype.kind in "fiu"
        and np.all(np.isfinite(a))
        and np.allclose(a, b, rtol=1e-9, atol=1e-9),
        message,
    )


def check_edges(raw, received):
    energies = np.array(raw)
    occupied, empty = energies[:, 3], energies[:, 4]
    local = empty - occupied
    expected = dict(
        vbm_eV=max(occupied),
        cbm_eV=min(empty),
        gap_eV=min(empty) - max(occupied),
        direct_eV=min(local),
        vbm=np.argmax(occupied),
        cbm=np.argmin(empty),
        directIndex=np.argmin(local),
    )
    for field, value in expected.items():
        close(received[field], value, f"Incorrect {field}")
    return expected


def check_density(raw, weights, width, multiplicity, received):
    """Sample the exact weighted Gaussian sum independently of the UI window loop."""
    weights = np.array(weights)
    close(weights.sum(), 1, "Expected normalized mesh weights")
    require(np.all(weights > 0), "Expected positive mesh weights")
    low = float(np.min(raw)) - 7 * width
    high = float(np.max(raw)) + 7 * width
    samples = max(800, int(np.ceil(4 * (high - low) / width))) + 1
    grid = np.linspace(low, high, samples)
    close(received["grid"], grid, "Unexpected density axis")
    # Bound memory even for a narrow kernel and many irreducible points.
    density = np.zeros(samples)
    for row, weight in zip(raw, weights, strict=True):
        for value in row:
            density += weight * np.exp(-0.5 * ((grid - value) / width) ** 2)
    density *= multiplicity / (np.sqrt(2 * np.pi) * width)
    close(received["perUnit"], density, "Density values do not reproduce")
    close(received["integral"], np.trapezoid(density, grid), "Incorrect DOS integral")
    close(received["integral"], multiplicity * len(raw[0]), "State count mismatch")


def check_valley(path, bands, received):
    gamma, x = (
        next(row["index"] for row in path["ticks"] if row["label"] == name) for name in ("Γ", "X")
    )
    distances = np.array(path["distance_invA"])
    center = gamma + np.argmin(bands[gamma : x + 1, 4])
    for r, fit in zip((1, 2, 3), received, strict=True):
        indices = np.arange(center - r, center + r + 1)
        k = distances[indices] - distances[center]
        values = bands[indices, 4]
        a, b, c = np.polyfit(k, values, 2)
        minimum = distances[center] - b / (2 * a)
        residual = np.sqrt(np.mean((a * k**2 + b * k + c - values) ** 2))
        close(fit["longitudinal_me"], 7.619964221937169 / (2 * a), "Incorrect fitted mass")
        close(fit["rms_meV"], 1000 * residual, "Incorrect fit residual")
        close(fit["halfWidth_invA"], k[-1], "Incorrect fit width")
        close(
            fit["fraction"],
            (minimum - distances[gamma]) / (distances[x] - distances[gamma]),
            "Incorrect valley position",
        )
        require(fit["points"] == 2 * r + 1 and fit["center"] == center, "Wrong fit window")


def check_convergence(runs, steps, tolerance):
    prior_energy = prior_gap = prior_mesh = prior_cutoff = None
    for raw, step in zip(runs, steps, strict=True):
        current = check_edges(raw["eV"], step)
        for field in ("mesh", "cutoff_eV", "iterations", "energy_eV_atom"):
            require(step[field] == raw[field], "SCF metadata mismatch")
        require(step["points"] == len(raw["k"]), "Irreducible point count mismatch")
        same_mesh = raw["mesh"] == prior_mesh
        same_cutoff = raw["cutoff_eV"] == prior_cutoff
        if same_mesh == same_cutoff:
            require(
                step["changed"] == "Reference"
                and step["within"] is None
                and step["delta_meV_atom"] is None
                and step["delta_gap_meV"] is None,
                "Expected reference row",
            )
        else:
            de = (raw["energy_eV_atom"] - prior_energy) * 1000
            dg = (current["gap_eV"] - prior_gap) * 1000
            close(step["delta_meV_atom"], de, "SCF energy change mismatch")
            close(step["delta_gap_meV"], dg, "SCF gap change mismatch")
            require(step["within"] is bool(max(abs(de), abs(dg)) <= tolerance), "Bad threshold")
            require(
                step["changed"] == ("Cutoff" if prior_mesh == raw["mesh"] else "k mesh"),
                "Wrong step type",
            )
        prior_energy = raw["energy_eV_atom"]
        prior_gap = current["gap_eV"]
        prior_mesh = raw["mesh"]
        prior_cutoff = raw["cutoff_eV"]


def check_nested(scan, received):
    for stride, row in zip((8, 4, 2, 1), received, strict=True):
        energies = np.array(scan["bands"]["eV"])[::stride]
        axis = np.array(scan["path"]["distance_invA"])[::stride]
        require(row["samples"] == len(axis), "Wrong Γ–X sample count")
        close(row["step_invA"], axis[1] - axis[0], "Incorrect Γ–X spacing")
        path = dict(
            ticks=[dict(index=0, label="Γ"), dict(index=len(axis) - 1, label="X")],
            distance_invA=axis,
        )
        check_edges(energies, row["edge"])
        check_valley(path, energies, row["fits"])


def check_matches(atlas, received):
    """Compare independently VBM-aligned spectra at identical k points."""
    paths = [(8, atlas["electronic"]["bands"])]
    paths.extend((row["mesh"], row["bands"]) for row in atlas["refinement"]["paths"])
    previous = None
    for (mesh, raw), result in zip(paths, received, strict=True):
        require(result["mesh"] == mesh, "Mismatched density")
        energies = np.array(raw["eV"])
        relative = energies - energies[:, 3].max()
        gap = relative[:, 4].min()
        close(result["gap_eV"], gap, "Mismatched path gap")
        close(result["direct_eV"], np.diff(energies[:, 3:5]).min(), "Mismatched direct gap")
        if previous is None:
            require(
                all(
                    result[key] is None for key in ("delta_gap_meV", "rmsShift_meV", "maxShift_meV")
                ),
                "Expected a reference path",
            )
        else:
            changes = 1000 * (relative - previous)
            close(
                result["delta_gap_meV"], 1000 * (gap - previous[:, 4].min()), "Gap shift mismatch"
            )
            close(result["rmsShift_meV"], np.sqrt(np.mean(changes**2)), "RMS shift mismatch")
            close(result["maxShift_meV"], np.abs(changes).max(), "Maximum shift mismatch")
        previous = relative


def check_controls(settings, limits):
    require(settings.keys() == limits.keys(), "Unexpected settings")
    for key, (low, high) in limits.items():
        types = (float, int) if key in ("mass_u", "sigmaTHz") else (int,)
        value = settings[key]
        require(type(value) in types and low <= value <= high, f"Invalid {key}")


def check_electronic(bands, mesh, result, sigma):
    edge = check_edges(bands, result["edge"])
    close(result["bands"], bands - edge["vbm_eV"], "Wrong band reference")
    check_edges(mesh["eV"], result["meshEdge"])
    check_density(
        np.array(mesh["eV"]) - edge["vbm_eV"],
        mesh["weights"],
        sigma / 1000,
        2,
        result["electronic"],
    )
    return float(edge["gap_eV"])


def replay_reference(atlas, packet):
    require(
        packet.get("cell") in atlas.get("references", []), "Unknown reference geometry or spectra"
    )
    for key in ("versions", "method"):
        require(packet.get(key) == atlas[key], "Inconsistent reference method")
    require(
        packet.get("runtime") == atlas["refinement"]["runtime"],
        "Inconsistent reference implementation",
    )
    settings, result, cell = packet["settings"], packet["result"], packet["cell"]
    check_controls(settings, {"sigmaMeV": (40, 400), "toleranceMeV": (1, 50)})
    check_convergence(cell["runs"], result["convergence"], settings["toleranceMeV"])
    gap = check_electronic(
        np.array(cell["bands"]["eV"]), cell["runs"][-1], result, settings["sigmaMeV"]
    )
    return {
        "reference": cell["source"]["id"],
        "path_gap_eV": gap,
        "states_per_cell": result["electronic"]["integral"],
    }


def replay(packet):
    atlas = json.loads(ATLAS.read_bytes())
    if packet.get("schema") == "spectra-reference-1":
        return replay_reference(atlas, packet)
    require(packet.get("schema") == "spectra-si-run-1", "Unknown quantum export")
    if "refinement" not in packet.get("atlas", {}):
        # Support the original 8³ density export. Every original field must agree.
        atlas.pop("refinement", None)
        atlas.pop("references", None)
    require(packet.get("atlas") == atlas, "Source data differ from the bundled silicon calculation")
    settings, result = packet["settings"], packet["calculation"]
    limits = {
        "sigmaMeV": (40, 400),
        "sigmaTHz": (0.05, 0.6),
        "mass_u": (27, 31),
        "temperature": (5, 1200),
        "toleranceMeV": (1, 50),
        "displacement": (0, 1),
    }
    if "densityMesh" in settings:
        limits["densityMesh"] = (8, 28)
    check_controls(settings, limits)
    electronic = atlas["electronic"]
    runs = electronic["runs"].copy()
    spectra = {8: (electronic["bands"], electronic["dos"])}
    tolerance = settings["toleranceMeV"]
    if "refinement" in atlas:
        refine = atlas["refinement"]
        runs.extend(refine["runs"])
        check_matches(atlas, result["refinement"]["paired"])
        check_nested(refine["valley"], result["refinement"]["valley"])
        check_convergence(
            refine["cutoffs"],
            result["refinement"]["cutoffs"],
            tolerance,
        )
        by_mesh = {row["mesh"]: row for row in refine["runs"]}
        for item in refine["paths"]:
            spectra[item["mesh"]] = (item["bands"], by_mesh[item["mesh"]])
    chosen = settings.get("densityMesh", 8)
    require(chosen in spectra, "Unavailable density")
    path, mesh = spectra[chosen]
    bands = np.array(path["eV"])
    gap = check_electronic(bands, mesh, result, settings["sigmaMeV"])
    check_valley(atlas["path"], bands, result["valley"])
    check_convergence(runs, result["convergence"], tolerance)
    index = settings["displacement"]
    phonon = atlas["phonons"][index]
    factor = np.sqrt(phonon["mass_u"] / settings["mass_u"])
    close(result["massScale"], factor, "Incorrect mass scaling")
    frequencies = np.array(phonon["frequencies_THz"])
    close(result["frequencies_THz"], factor * frequencies, "Incorrect mode frequencies")
    diff = np.abs(frequencies - np.array(atlas["phonons"][1 - index]["frequencies_THz"]))
    close(
        result["sensitivity_THz"], factor * diff.max(axis=1), "Incorrect displacement sensitivity"
    )
    close(result["maxShift_THz"], factor * diff.max(), "Incorrect maximum displacement shift")
    gamma = atlas["path"]["ticks"][1]["index"]
    distances = np.array(atlas["path"]["distance_invA"])
    for label, direction, row in zip(("Γ–L", "Γ–X"), (-1, 1), result["acoustic"], strict=True):
        require(row["direction"] == label, "Invalid acoustic direction")
        points = gamma + direction * np.arange(1, 4)
        q = np.abs(distances[points] - distances[gamma])
        angular = 0.2 * np.pi * factor * frequencies[points, :3]
        speed = np.linalg.lstsq(q[:, None], angular, rcond=None)[0][0]
        close(row["speeds_km_s"], speed, "Acoustic fit mismatch")
        close(row["maxChange_km_s"], np.max(np.abs(speed - angular[0] / q[0])), "Wrong slope shift")
    grid = phonon["dos"]
    values = factor * np.array(grid["frequencies_THz"])
    close(result["minimumMesh_THz"], values.min(), "Incorrect minimum mesh frequency")
    check_density(values, grid["weights"], settings["sigmaTHz"], 1, result["vibrational"])
    if np.any(values < 0):
        require(result["heat_J_molK"] is None, "Imaginary mode in the integration mesh")
    else:
        u = 47.992430733662204 * values / (2 * settings["temperature"])
        mode = np.ones_like(u)
        np.divide(u, np.sinh(u), out=mode, where=u > 0)
        heat = 8.31446261815324 / 2 * np.average((mode**2).sum(axis=1), weights=grid["weights"])
        close(result["heat_J_molK"], heat, "Heat capacity mismatch")
    return {
        "path_gap_eV": gap,
        "states_per_cell": result["electronic"]["integral"],
        "modes_per_cell": result["vibrational"]["integral"],
        "heat_J_molK": result["heat_J_molK"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument(
        "--forces", action="store_true", help="Reconstruct both displacement studies"
    )
    args = parser.parse_args()
    if not args.run and not args.forces:
        parser.error("Supply an exported quantum run or request --forces")
    if args.run:
        if args.run.stat().st_size > 2 * 1024 * 1024:
            parser.error("Quantum export exceeds 2 MiB")
        print(json.dumps(replay(json.loads(args.run.read_bytes())), indent=2))
    if args.forces:
        from research.quantum import replay_forces

        replay_forces(json.loads(ATLAS.read_bytes()))

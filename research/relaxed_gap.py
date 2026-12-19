"""Re-score the final fixed-cell ionic snapshot on the initial multi-k mesh.

The Γ-only geometry is used as-is, with its convergence status retained.
Neither the absolute gap nor the change implies a quasiparticle excitation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from research.sources import ATLAS


def fingerprint(geometry, params):
    return hashlib.sha256(json.dumps([geometry, params], sort_keys=True).encode()).hexdigest()


def reconcile(row, series, start, end):
    geometry = row["nominal"]["structure"]
    origin = series["steps"][0]
    last = series["steps"][-1]
    if row["formula"] != series["formula"] or len(series["steps"]) < 2:
        raise ValueError("Mismatched trajectory")
    if series["input_sha256"] != fingerprint(geometry, series["params"]):
        raise ValueError("Input geometry mismatch")
    pos = {**geometry, "coords": last["coords"]}
    if (
        end["params"] != start["params"]
        or end["grid"] != start["grid"]
        or end["electrons"] != start["electrons"]
    ):
        raise ValueError("Incompatible basis, setup, grid or k mesh")
    for data, cell in [(start, geometry), (end, pos)]:
        if (
            data["input_sha256"] != fingerprint(cell, data["params"])
            or len(cell["species"]) != data["atoms"]
        ):
            raise ValueError("Wrong structure for fixed-mesh calculation")
    return dict(
        step=len(series["steps"]) - 1,
        initial=start,
        final=end,
        delta_eV=end["gap_eV"] - start["gap_eV"],
        delta_gamma_eV=last["gap"] - origin["gap"],
        delta_meV_atom=1000 * (end["eV_per_atom"] - start["eV_per_atom"]),
    )


def run(root, folder):
    from research.electronic import calculation

    series = json.loads((root / "trajectory.json").read_bytes())
    row = json.loads((ATLAS / "relax.json").read_bytes())[0]
    start = json.loads((ATLAS / "electronic.json").read_bytes())[row["formula"]]["coarse"]
    geom = {**row["nominal"]["structure"], "coords": series["steps"][-1]["coords"]}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("fixed-" + str(len(series["steps"]) - 1))
    end = calculation(path, geom, "coarse", custom_mesh=start["params"]["mesh"])
    out = reconcile(row, series, start, end)
    series["matched"] = out
    file = ATLAS / "trajectory.json"
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(series, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(file)
    print({k: v for k, v in out.items() if k not in {"initial", "final"}}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trajectory", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.trajectory, a.out)

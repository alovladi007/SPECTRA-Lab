"""Finite minimax design search, using the Studio's released optical constants.

The search considers *every* pair of thicknesses in the declared grid.
Take the upper envelope over angles first, then compute the maximum over each
square tolerance neighborhood. No continuous optimum is implied.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.ndimage import maximum_filter

from research.alexandria import digest
from research.sources import ATLAS
from services.analysis.app.methods.optical.ellipsometry import stack_amplitudes

KERNEL = Path(__file__).with_suffix(".c")
SOURCE = ATLAS / "optics.json"
CAPS = list(range(0, 71, 10))
BUDGETS = [100, 150, 200, 400]
TOLERANCES = list(range(10))


def compile_grid(root):
    dest = root / "grid.so"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-ffp-contract=off",
            "-std=c99",
            "-fPIC",
            "-shared",
            str(KERNEL),
            "-o",
            str(dest),
        ],
        check=True,
    )
    kernel = ctypes.CDLL(str(dest)).accumulate_grid
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    kernel.argtypes = [ctypes.c_size_t, ctypes.c_size_t] + [f64] * 7
    kernel.restype = None
    return kernel


def arrays(data):
    lam = np.array(data["wavelength"], float)
    indices = {k: np.asarray(a) @ np.array([1, 1j]) for k, a in data["nk"].items()}
    if not np.array_equal(lam, np.arange(400, 1001, 5)) or any(
        len(v) != len(lam)
        or not np.all(np.isfinite(v))
        or (v.imag < 0).any()
        or (v.real <= 0).any()
        for v in indices.values()
    ):
        raise ValueError("Unexpected optical index table")
    return lam, indices


def surface(kernel, lam, indices, pair, axis, angle):
    # Flatten the substrate and the lower film, then reuse their reflection
    # at every upper thickness. Keep both polarizations separate until power.
    media = np.stack([np.ones_like(lam), indices[pair[0]], indices[pair[1]], indices["Si"]])
    kz = np.sqrt(media**2 - np.sin(np.deg2rad(angle)) ** 2)
    top, bottom = [np.exp(4j * np.pi * axis[:, None] * q / lam) for q in kz[1:3]]
    result = np.zeros((len(axis), len(axis)))
    for admittance in (kz, media**2 / kz):
        r0, r1, r2 = (admittance[:-1] - admittance[1:]) / (admittance[:-1] + admittance[1:])
        effective = (r1 + r2 * bottom) / (1 + r1 * r2 * bottom)
        if any(a.shape != (len(axis), len(lam)) for a in (top, effective)) or r0.shape != lam.shape:
            raise ValueError("Wrong kernel dimensions")
        args = [
            np.ascontiguousarray(v, dtype=np.float64)
            for a in (r0, top, effective)
            for v in (a.real, a.imag)
        ]
        kernel(len(axis), len(lam), *args, result)
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise ValueError("Unphysical result")
    return result


def reference(lam, indices, pair, d, angle):
    rs, rp = stack_amplitudes(lam, angle, list(zip((indices[k] for k in pair), d)), indices["Si"])
    return float((0.5 * (abs(rs) ** 2 + abs(rp) ** 2)).mean())


def select(envelope, angles, axis, subdivisions):
    pad = max(TOLERANCES) * subdivisions
    core = slice(pad, len(axis) - pad)
    sums = axis[core, None] + axis[None, core]
    out = []
    for tolerance in TOLERANCES:
        radius = tolerance * subdivisions
        worst = maximum_filter(envelope, size=2 * radius + 1)[core, core]
        for budget in BUDGETS:
            i, j = np.unravel_index(np.argmin(np.where(sums <= budget, worst, np.inf)), worst.shape)
            optimum = worst[i, j]
            a, b = i + pad, j + pad
            region = envelope[a - radius : a + radius + 1, b - radius : b + radius + 1]
            u, v = np.unravel_index(np.argmax(region), region.shape)
            p, q = a - radius + u, b - radius + v
            if optimum != envelope[p, q] or not np.isfinite(optimum):
                raise ValueError("Incorrect tolerance witness")
            out.append(
                [
                    float(axis[a]),
                    float(axis[b]),
                    float(optimum),
                    int(angles[p, q]),
                    float(axis[p]),
                    float(axis[q]),
                ]
            )
    return out


def solve(kernel, lam, indices, pair, subdivisions):
    axis = np.arange(subdivisions, 209 * subdivisions + 1) / subdivisions
    peak = np.zeros((len(axis), len(axis)))
    angles = np.zeros(peak.shape, dtype=np.uint8)
    choices = []
    start = time.monotonic()
    for degree in range(max(CAPS) + 1):
        grid = surface(kernel, lam, indices, pair, axis, degree)
        a, b = degree * 829 % len(axis), degree * 401 % len(axis)
        check = reference(lam, indices, pair, (axis[a], axis[b]), degree)
        if abs(grid[a, b] - check) > 2e-12:
            raise ValueError("Kernel differs from analysis solver")
        angles[grid > peak] = degree
        np.maximum(peak, grid, out=peak)
        if degree in CAPS:
            choices.extend(select(peak, angles, axis, subdivisions))
            print(pair, degree, round(time.monotonic() - start, 1), flush=True)
    return choices


def validate(lam, indices, pair, choices):
    for a, b, w, angle, x, y in choices:
        if abs(reference(lam, indices, pair, (x, y), angle) - w) > 2e-12:
            raise ValueError(f"Witness mismatch for {pair} at {a}, {b}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--subdivisions", type=int, default=4, choices=[1, 2, 4, 8])
    parser.add_argument("--pairs", type=int, nargs="+", choices=range(20), default=list(range(20)))
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    data = json.loads(SOURCE.read_bytes())
    lam, indices = arrays(data)
    identity = dict(
        source=digest(SOURCE),
        kernel=digest(KERNEL),
        code=digest(Path(__file__)),
        subdivisions=args.subdivisions,
        angle_caps=CAPS,
        budgets=BUDGETS,
        tolerances=TOLERANCES,
    )
    payload = dict(**identity, designs=[])
    with tempfile.TemporaryDirectory() as tmp:
        kernel = None
        for i, design in enumerate(data["designs"]):
            if not args.publish and i not in args.pairs:
                continue
            pair = design["films"]
            path = args.cache / f"grid-{i}.json"
            if not path.exists() and not args.publish:
                if kernel is None:
                    kernel = compile_grid(Path(tmp))
                rows = solve(kernel, lam, indices, pair, args.subdivisions)
                validate(lam, indices, pair, rows)
                temp = path.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(dict(identity=identity, films=pair, rows=rows), allow_nan=False)
                )
                os.replace(temp, path)
            saved = json.loads(path.read_bytes())
            if (
                saved["identity"] != identity
                or saved["films"] != pair
                or len(saved["rows"]) != len(CAPS) * len(TOLERANCES) * len(BUDGETS)
            ):
                raise ValueError(f"Stale grid {path}")
            validate(lam, indices, pair, saved["rows"])
            payload["designs"].append(dict(films=pair, rows=saved["rows"]))
    if args.publish:
        (ATLAS / "film_grid.json").write_text(
            json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    main()

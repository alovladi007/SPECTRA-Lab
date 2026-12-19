"""Anti-reflection film pair search with multi-angle tolerance checks."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import differential_evolution

from research.alexandria import digest
from research.sources import ATLAS
from services.analysis.app.methods.optical.ellipsometry import stack_amplitudes

REVISION = "e6d15e364f70de1cad8a96a20f75689f2fba8b21"
RECORDS = {
    "Si": "Green-2008",
    "SiO2": "Malitson",
    "Si3N4": "Luke",
    "HfO2": "Al-Kuhaili",
    "TiO2": "Siefke",
    "MgF2": "Dodge-o",
}
LAM = np.arange(400, 1001, 5)
CORNERS = np.array(list(itertools.product([-3, 0, 3], repeat=2)))


def optical_constants(entry):
    w = LAM / 1000
    if entry["type"] == "tabulated nk":
        data = np.array(
            [line.split() for line in entry["data"].splitlines() if line.strip()], float
        )
        if np.any(np.diff(data[:, 0]) <= 0) or w.min() < data[0, 0] or w.max() > data[-1, 0]:
            raise ValueError("Out of range")
        return np.interp(w, data[:, 0], data[:, 1]) + 1j * np.interp(w, data[:, 0], data[:, 2])
    lo, hi = map(float, entry["wavelength_range"].split())
    if lo > w.min() or hi < w.max():
        raise ValueError("Extrapolation")
    c, *pairs = map(float, entry["coefficients"].split())
    if entry["type"] == "formula 1":
        return np.sqrt(
            1 + c + sum(a * w * w / (w * w - b * b) for a, b in zip(pairs[::2], pairs[1::2]))
        )
    if entry["type"] == "formula 5":
        return c + sum(a * w**b for a, b in zip(pairs[::2], pairs[1::2]))
    raise ValueError("Unknown dispersion")


def spectrum(indices, materials, thickness, angle, step=1):
    layers = [(indices[m][::step], d) for m, d in zip(materials, thickness)]
    rs, rp = stack_amplitudes(LAM[::step], angle, layers, indices["Si"][::step])
    return 0.5 * (abs(rs) ** 2 + abs(rp) ** 2)


def run(root):
    sources = {}
    indices = {}
    for material, name in RECORDS.items():
        path = f"database/data/main/{material}/nk/{name}.yml"
        raw = yaml.safe_load((root / path).read_text())
        sources[material] = dict(path=path, sha256=digest(root / path))
        indices[material] = optical_constants(raw["DATA"][0])
    results = []
    for pair in itertools.permutations(list(RECORDS)[1:], 2):

        def worst(d, step=4):
            # Largest band mean across sampled angles and thickness perturbations.
            vectors = (d + CORNERS).T[:, :, None]
            return max(
                float(spectrum(indices, pair, vectors, a, step).mean(axis=-1).max())
                for a in (0, 20, 40)
            )

        fit = differential_evolution(
            worst, [(10, 200)] * 2, popsize=10, maxiter=55, seed=73, tol=1e-6
        )
        d = fit.x.round(2)
        fine = worst(d, 1)
        dense = max(
            float(spectrum(indices, pair, (d + CORNERS).T[:, :, None], a).mean(axis=1).max())
            for a in range(0, 41, 2)
        )
        nominal = spectrum(indices, pair, d, 0)
        results.append(
            dict(
                films=pair,
                nm=d.tolist(),
                worst=fine,
                dense=dense,
                normal=float(nominal.mean()),
                converged=bool(fit.success),
                evaluations=fit.nfev,
                check=nominal.round(9).tolist(),
            )
        )
        print(pair, d, fine, dense, flush=True)
    results.sort(key=lambda r: r["worst"])
    out = dict(
        revision=REVISION,
        sources=sources,
        wavelength=LAM.tolist(),
        nk={k: np.stack([v.real, v.imag], axis=1).round(11).tolist() for k, v in indices.items()},
        designs=results,
        bare=float(spectrum(indices, [], [], 0).mean()),
    )
    (ATLAS / "optics.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)

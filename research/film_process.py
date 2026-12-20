"""Sample continuous thickness disturbances for each finite-grid coating.

The three scenarios use the same marginal uniform errors and the same incidence
angles. The only change is dependence between film errors. This sensitivity
study is a model calculation, not a measured process capability estimate.
"""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.stats import qmc

from research.alexandria import digest
from research.film_grid import arrays, BUDGETS, CAPS, reference, SOURCE, TOLERANCES
from research.sources import ATLAS
from services.analysis.app.methods.optical.ellipsometry import _interface_r, _snell_cos

SEED = 95314
LIMITS = [0.025, 0.03, 0.04, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
MODES = ["independent", "together", "opposite"]


def draws(power):
    return qmc.Sobol(d=3, seed=SEED, scramble=True).random_base2(power)


def settings(samples, cap, tol, a, b, mode):
    u, v, w = samples.T
    x = (2 * v - 1) * tol
    y = [(2 * w - 1) * tol, x, -x][mode]
    return u * cap, x + a, y + b


def band_means(lam, indices, pair, angle, top, lower):
    # Vectorize the service's interface equations over incidence and thickness.
    theta = np.deg2rad(angle[:, None])
    sine = np.sin(theta)
    media = [np.ones_like(lam, dtype=complex), indices[pair[0]], indices[pair[1]], indices["Si"]]
    cos = [np.cos(theta)] + [_snell_cos(n, sine) for n in media[1:]]
    rs, rp = _interface_r(media[2], cos[2], media[3], cos[3])
    for i, d in [(2, lower), (1, top)]:
        phase = np.exp((4j * np.pi / lam) * d[:, None] * media[i] * cos[i])
        s, p = _interface_r(media[i - 1], cos[i - 1], media[i], cos[i])
        rs *= phase
        rp *= phase
        rs = (s + rs) / (1 + s * rs)
        rp = (p + rp) / (1 + p * rp)
    return 0.5 * (abs(rs) ** 2 + abs(rp) ** 2).mean(axis=1)


def summarize(lam, indices, pair, args):
    values = np.concatenate(
        [
            band_means(lam, indices, pair, *[v[i : i + 128] for v in args])
            for i in range(0, len(args[0]), 128)
        ]
    )
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Nonphysical simulation")
    i = int(values.argmax())
    a, x, y = [v[i] for v in args]
    if abs(reference(lam, indices, pair, [x, y], a) - values[i]) > 2e-12:
        raise ValueError("Analysis solver mismatch")
    return [
        *(np.quantile(values, [0.5, 0.95, 0.99]).round(10).tolist()),
        round(float(values[i]), 10),
        i,
        *np.searchsorted(np.sort(values), LIMITS, side="right").tolist(),
    ]


def run(grid, lam, indices, samples):
    cache = {}
    start = time.monotonic()
    rows = []
    for i, (a, b, *_) in enumerate(grid["rows"]):
        cap = CAPS[i // (len(BUDGETS) * len(TOLERANCES))]
        tol = TOLERANCES[(i // len(BUDGETS)) % len(TOLERANCES)]
        values = []
        for mode in range(3):
            key = (cap, tol, a, b, mode if tol else 0)
            if key not in cache:
                params = settings(samples, cap, tol, a, b, mode)
                cache[key] = summarize(lam, indices, grid["films"], params)
            values.append(cache[key])
        rows.append(values)
        if (i + 1) % 40 == 0:
            print(grid["films"], i + 1, len(cache), round(time.monotonic() - start, 1), flush=True)
    return dict(films=grid["films"], rows=rows, simulations=len(cache))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--power", type=int, choices=range(8, 16), default=12)
    p.add_argument("--pairs", type=int, nargs="+", choices=range(20), default=list(range(20)))
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    samples = draws(args.power)
    identity = dict(
        seed=SEED,
        n=len(samples),
        limits=LIMITS,
        modes=MODES,
        source=digest(SOURCE),
        script=digest(Path(__file__)),
    )
    data = json.loads(SOURCE.read_bytes())
    lam, indices = arrays(data)
    output = dict(**identity, designs=[])
    for i in args.pairs:
        path = args.root / f"grid-{i}.json"
        info = json.loads(path.read_bytes())
        if (
            info["films"] != data["designs"][i]["films"]
            or info["identity"]["source"] != identity["source"]
        ):
            raise ValueError("Inconsistent design input")
        saved = args.root / f"process-{i}.json"
        if not saved.exists() and not args.publish:
            result = run(info, lam, indices, samples)
            tmp = saved.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(identity=identity, grid=digest(path), design=result),
                    allow_nan=False,
                    separators=(",", ":"),
                )
            )
            os.replace(tmp, saved)
        record = json.loads(saved.read_bytes())
        if record["identity"] != identity or record["grid"] != digest(path):
            raise ValueError("Inconsistent process cache")
        output["designs"].append(record["design"])
    if args.publish:
        full = ATLAS / "film_grid.json"
        grid = json.loads(full.read_bytes())
        if args.pairs != list(range(20)) or any(
            d["rows"] != json.loads((args.root / f"grid-{i}.json").read_bytes())["rows"]
            for i, d in enumerate(grid["designs"])
        ):
            raise ValueError("Unmatched grid release")
        output["grid"] = digest(full)
        (ATLAS / "film_process.json").write_text(
            json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    main()

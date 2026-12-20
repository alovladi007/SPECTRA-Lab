"""Recheck fixed coating choices on independent randomized integration points.

Only the designs that disagreed in the initial comparison are evaluated.
The physical model and grid choices are frozen before seeing these draws.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from research.alexandria import digest
from research.sources import ATLAS

GRID = ATLAS / "film_grid.json"
PROCESS = ATLAS / "film_process.json"
TARGET = ATLAS / "film_confirmation.json"
SEEDS = list(range(681009, 681041))
N = 4096


def comparisons(grid, process):
    # The selection table is indexed by cap, error tolerance, nominal limit
    # and band-mean threshold. A tie is resolved by the original grid order.
    for i in range(len(grid["angle_caps"]) * len(grid["tolerances"]) * len(grid["budgets"])):
        ordered = sorted(
            range(len(grid["designs"])), key=lambda d: (grid["designs"][d]["rows"][i][2], d)
        )
        for t, _ in enumerate(process["limits"]):

            def minimum_count(d):
                return min(row[5 + t] for row in process["designs"][d]["rows"][i])

            chosen = max(ordered, key=minimum_count)
            if chosen != ordered[0]:
                yield i, t, ordered[0], chosen


def metadata():
    return dict(
        grid=digest(GRID),
        process=digest(PROCESS),
        script=digest(Path(__file__)),
        model=digest(Path(__file__).with_name("film_process.py")),
        seeds=SEEDS,
        n=N,
    )


def key(grid, i, design):
    upper, lower = grid["designs"][design]["rows"][i][:2]
    position = i // len(grid["budgets"])
    cap, tol = divmod(position, len(grid["tolerances"]))
    return design, upper, lower, grid["angle_caps"][cap], grid["tolerances"][tol]


def simulate(configuration, films, limits, lam, indices, draws):
    import numpy as np

    from research.film_process import band_means, settings

    _, a, b, cap, tol = configuration
    counts = []
    for samples in draws:
        runs = []
        for mode in range(3 if tol else 1):
            params = settings(samples, cap, tol, a, b, mode)
            values = np.concatenate(
                [
                    band_means(lam, indices, films, *[arg[i : i + 64] for arg in params])
                    for i in range(0, len(samples), 64)
                ]
            )
            if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError("Invalid reflectance")
            runs.append(np.searchsorted(np.sort(values), limits, side="right").tolist())
        counts.append(runs if tol else runs * 3)
    return counts


def run(cache, publish=False):
    from scipy.stats import qmc

    from research.film_grid import arrays, SOURCE

    grid = json.loads(GRID.read_bytes())
    process = json.loads(PROCESS.read_bytes())
    header = metadata()
    if (
        process["grid"] != header["grid"]
        or process["source"] != digest(SOURCE)
        or process["script"] != header["model"]
        or process["seed"] in SEEDS
        or process["n"] != N
    ):
        raise ValueError("Unexpected initial sample")
    comparisons_list = list(comparisons(grid, process))
    targets = defaultdict(set)
    for i, t, low, high in comparisons_list:
        for design in (low, high):
            targets[key(grid, i, design)].add(t)
    lam, indices = arrays(json.loads(SOURCE.read_bytes()))
    draws = [qmc.Sobol(d=3, scramble=True, seed=s).random_base2(12) for s in SEEDS]
    cache.mkdir(parents=True, exist_ok=True)
    lookup = {}
    spectra = 0
    for j, config in enumerate(sorted(targets)):
        path = cache / f"design-{j}.json"
        header_row = dict(header, config=list(config))
        if not path.exists():
            if publish:
                raise ValueError(f"Missing file {path}")
            films = grid["designs"][config[0]]["films"]
            counts = simulate(config, films, process["limits"], lam, indices, draws)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(identity=header_row, counts=counts)))
            tmp.replace(path)
        saved = json.loads(path.read_bytes())
        if saved["identity"] != header_row:
            raise ValueError(f"Incompatible checkpoint {path}")
        for t in targets[config]:
            lookup[config, t] = [[mode[t] for mode in trial] for trial in saved["counts"]]
        spectra += N * len(SEEDS) * (3 if config[-1] else 1)
        print(j + 1, "of", len(targets), "designs", spectra, "spectra", flush=True)
    if publish:
        cases = [
            [i, t, low, high, lookup[key(grid, i, low), t], lookup[key(grid, i, high), t]]
            for i, t, low, high in comparisons_list
        ]
        TARGET.write_text(
            json.dumps(dict(**header, spectra=spectra, cases=cases), separators=(",", ":")) + "\n"
        )
        check_confirmation()


def check_confirmation():
    grid = json.loads(GRID.read_bytes())
    process = json.loads(PROCESS.read_bytes())
    result = json.loads(TARGET.read_bytes())
    if any(result[k] != v for k, v in metadata().items()):
        raise ValueError("Changed confirmation inputs")
    if len(result["cases"]) != 83 or len(set(SEEDS + [process["seed"]])) != len(SEEDS) + 1:
        raise ValueError("Unexpected selection or reused seed")
    seen = defaultdict(dict)
    for spec, row in zip(comparisons(grid, process), result["cases"], strict=True):
        if list(spec) != row[:4]:
            raise ValueError("Changed candidate comparison")
        i, t, low, high = spec
        for d, runs in zip([low, high], row[4:], strict=True):
            config = key(grid, i, d)
            if len(runs) != len(SEEDS) or seen[config].setdefault(t, runs) != runs:
                raise ValueError("Inconsistent results")
            for counts in runs:
                if (
                    len(counts) != 3
                    or any(type(n) is not int or n < 0 or n > N for n in counts)
                    or (config[-1] == 0 and len(set(counts)) != 1)
                ):
                    raise ValueError("Invalid paired counts")
    for table in seen.values():
        keys = sorted(table)
        for a, b in zip(keys, keys[1:]):
            if any(x > y for u, v in zip(table[a], table[b]) for x, y in zip(u, v)):
                raise ValueError("Cumulative counts decreased")
    expected = sum(N * len(SEEDS) * (3 if k[-1] else 1) for k in seen)
    if len(seen) != 52 or result["spectra"] != expected:
        raise ValueError("Unexpected scenario count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.publish)

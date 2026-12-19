"""Stream noisy test mixtures based on source curves, never fitted peak lists."""

import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from research.diffraction import ATLAS, patterns, source


def run(root):
    db = json.loads((ATLAS / "powder.json").read_bytes())
    names = [r[0] for r in db["reference"]]
    with ZipFile(source(root)) as z:
        signals = dict(patterns(z))
    rng = np.random.default_rng(3953)
    order = rng.permutation(len(names))
    with gzip.open(root / "profiles.ndjson.gz", "wt") as file:
        for idx, i in enumerate(order):
            a = names[i]
            b = names[order[(idx + 1) % len(names)]]
            shift = int(rng.choice([-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]))
            for mode in ["pure", "mixed"]:
                y = signals[a].copy()
                if mode == "mixed":
                    y = 0.7 * y + 0.3 * signals[b]
                v = np.roll(y, shift)
                if shift > 0:
                    v[:shift] = 0
                elif shift < 0:
                    v[shift:] = 0
                v += np.linspace(0.012, 0.035, len(v)) + rng.uniform(0, 0.025, len(v))
                row = [
                    a,
                    b if mode == "mixed" else None,
                    shift,
                    np.rint(v * 100000).astype(int).tolist(),
                ]
                file.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)

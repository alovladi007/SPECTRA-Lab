"""Measured SMU data with an independent bounded nonlinear fit of V(I)."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from research.alexandria import digest
from research.sources import ATLAS

PIN = Path(__file__).with_name("junction.json")
REV = "eb3630f1bc57d71ea3b39652beac6ad36ab29a6e"


def fit(rows):
    """Three-parameter Shockley with a series term. Use multiple seeds."""
    x = np.array(rows)[:, 2]
    y = np.array(rows)[:, 1]

    def residual(theta):
        z, a, r = theta
        return a * np.log1p(x / np.exp(z)) + r * x - y

    opts = [
        least_squares(
            residual,
            [z, 0.04, 0.25],
            bounds=([-60, 0.001, 0], [-1, 1, 1e6]),
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=5000,
        )
        for z in (-34, -24, -14)
    ]
    val = min(opts, key=lambda t: t.cost)
    if not val.success:
        raise ValueError(val.message)
    z, a, r = val.x
    return dict(
        n=len(rows),
        saturation=float(np.exp(z)),
        slope=float(a),
        series=float(r),
        rms=float(np.sqrt(np.mean(val.fun**2))),
    )


def export(root):
    files = json.loads(PIN.read_text())
    report = dict(
        revision=REV,
        source="https://github.com/blueberrye-io/diode-iv-measurements/tree/" + REV,
        credit="Spitzlsperger Technologies GmbH (blueberrye.io) / electronobotics.de, CC BY 4.0. CSV converted to JSON. Nonfinite readings excluded. SPECTRA fitted the forward traces.",
        traces={},
    )
    for name, sha in files.items():
        f = root / "data" / name
        if digest(f) != sha:
            raise ValueError(f"File changed: {name}")
        with f.open(newline="") as src:
            reader = csv.reader(src)
            if next(reader) != ["v_set", "v_meas", "i_meas"]:
                raise ValueError("Unexpected header")
            points = [list(map(float, r)) for r in reader]
        good = [r for r in points if all(map(math.isfinite, r))]
        row = dict(sha256=sha, invalid=len(points) - len(good), points=good)
        if "forward" in name:
            row["reference"] = fit([v for v in good if v[1] > 0 and 1e-5 <= v[2] <= 0.04])
            print(name, row["reference"])
        report["traces"][f.stem] = row
    print(sum(len(r["points"]) for r in report["traces"].values()), "finite terminal readings")
    (ATLAS / "junction.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    export(p.parse_args().repo)

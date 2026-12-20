"""Check the first-order numerical drain-to-bulk conductance term."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from research.sources import ATLAS


def audit(path):
    with gzip.open(path, "rt") as f:
        reader = csv.reader(f)
        next(reader)
        # Stream directly into a contiguous array. Avoid retaining a Python
        # list and six boxed floats for every simulated point.
        values = (float(r[k]) for r in reader for k in (1, 6, 7, 8, 9, 10))
        a = np.fromiter(values, dtype=np.float64).reshape(-1, 6)
    t, d, b, reference, high, low = a.T
    expected = (d - b) * (1e-12 - 1e-15)
    displacement = high - low
    results = {}
    small = (abs(reference) < 1e-10) & (reference != 0)
    for name, m in [("small", small), ("above_microamp", abs(reference) >= 1e-6)] + [
        (f"small_{int(temp)}", small & (t == temp)) for temp in sorted(set(t))
    ]:
        count = m.sum()
        near = np.abs(displacement - expected) <= 0.01 * abs(expected)
        significant = abs(displacement) > abs(reference)
        results[name] = dict(
            n=int(count),
            exceeds=int(significant[m].sum()),
            within_one_percent=int(near[m].sum()),
            rms_shift_A=float(np.sqrt(np.mean(displacement[m] ** 2))),
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report = audit(p.parse_args().root / "comparisons.csv.gz")
    out = ATLAS / "devices.json"
    data = json.loads(out.read_text())
    assert report["small"]["n"] == data["summary"]["low"]
    assert report["small"]["exceeds"] == data["summary"]["exceeds_reference"]
    data["sensitivity"] = report
    out.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    print(report)

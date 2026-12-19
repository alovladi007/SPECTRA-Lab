"""Build independent powder references from opXRD structural metadata.

Collect only names in the separately verified measured corpus. No intensities
are used during simulation. The metadata can originate from refinement on
the very same pattern, so this is an internal consistency test.
"""

from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from stream_unzip import stream_unzip
from research.diffraction import peaks, project
from research.opxrd import decode, fetch, process
from research.sources import ATLAS


def structure(doc):
    from pymatgen.core import Lattice, Structure

    ph = decode(decode(decode(doc["label"])["phases"])[0])
    params = list(map(float, ph["lattice"].strip("()[]").split(",")))
    if len(params) != 6 or not np.isfinite(params).all():
        raise ValueError("Malformed parameters")
    cell = Lattice.from_parameters(*params)
    sites = [decode(v) for v in decode(ph["basis"])]
    elements = [re.match(r"^([A-Z][a-z]?)", a["symbol"])[1] for a in sites]
    coordinates = [[float(site[k]) for k in ("x", "y", "z")] for site in sites]
    if not np.isfinite(coordinates).all() or not 0 < cell.volume < 12000 or len(sites) > 512:
        raise ValueError("Structure outside resource limits")
    return Structure(cell, elements, coordinates, to_unit_cell=True)


def simulate(doc):
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    phase = structure(doc)
    if phase.volume / len(phase) > 150:
        raise ValueError("Check asymmetric unit")
    pattern = XRDCalculator(wavelength=1.5406, symprec=0).get_pattern(
        phase, two_theta_range=(5, 90)
    )
    x = project({"angle": pattern.x, "intensity": pattern.y})
    if not len(pattern.x) or x.max() <= 0:
        raise ValueError("No peaks")
    ps = peaks(x)
    if len(ps) < 6:
        raise ValueError("Sparse")
    return dict(points=ps, sites=len(phase), volume=phase.volume)


def collect(root):
    verified = root / "measured.ndjson.gz"
    with gzip.open(verified, "rt") as stream:
        measurements = {x["source"]: x for x in map(json.loads, stream)}
    existing = set(measurements)
    symbols = set(json.loads((ATLAS / "ensemble.json").read_bytes())["elements"])
    folder = root / "collected"
    folder.mkdir(exist_ok=True)
    for raw, _, parts in stream_unzip(fetch()):
        name = raw.decode("utf8", "replace")
        if name not in existing:
            for _ in parts:
                pass
            continue
        raw_doc = b"".join(parts)
        doc = json.loads(raw_doc)
        if process(doc, name, symbols) != measurements[name]:
            raise ValueError("Source mismatch")
        key = hashlib.sha256(name.encode()).hexdigest()
        entry = dict(name=name, sha256=hashlib.sha256(raw_doc).hexdigest(), label=doc["label"])
        with gzip.open(folder / (key + ".json.gz"), "wt") as f:
            json.dump(entry, f)
        existing.remove(name)
        if not existing:
            break
    if existing:
        raise ValueError("Missing records")


def calculate(root):
    folder = root / "recomputed"
    folder.mkdir(exist_ok=True)
    paths = sorted((root / "collected").glob("*.json.gz"))
    for i, path in enumerate(paths):
        out = folder / (path.name[:-3])
        if out.exists():
            continue
        with gzip.open(path, "rt") as f:
            doc = json.load(f)
        try:
            result = simulate(doc)
        except (TypeError, ValueError, RuntimeError, IndexError, ZeroDivisionError, KeyError) as e:
            result = dict(error=str(e)[:110])
        result.update(source=doc["name"], sha256=doc["sha256"])
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
        tmp.replace(out)
        if i % 25 == 0:
            print("Simulated", i, len(paths), result.get("error", "ok"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--collect", action="store_true")
    a = p.parse_args()
    if a.collect:
        collect(a.root)
    calculate(a.root)

"""Recompute Cu K-alpha powder references for the XBandgap archive.

Do not use the label appended to the angle columns for search or alignment.
A matching composition is insufficient to identify a polymorph or assign a gap.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile
import warnings

import numpy as np
from research.alexandria import digest
from research.sources import ATLAS

URL = "https://zenodo.org/records/20777921/files/exp_bandgap_dataset.zip"
SHA = "de6e56f269694b876aa8179ff61d7f06bea34a931fc77a155691a30dbb298c2b"
BASE = "exp_bandgap_dataset/"
ANGLE = np.linspace(5, 90, 1701)
WAVELENGTH = 1.5406


def source(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "xbandgap.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as inp, tmp.open("wb") as out:
            shutil.copyfileobj(inp, out)
        if digest(tmp) != SHA:
            raise ValueError("XBandgap content mismatch")
        tmp.replace(path)
    if digest(path) != SHA:
        raise ValueError("XBandgap checksum mismatch")
    return path


def read(z, name):
    with io.TextIOWrapper(z.open(BASE + name + ".csv"), encoding="utf8") as inp:
        yield from csv.reader(inp)


def patterns(z):
    rows = read(z, "xrd_patterns")
    if next(rows) != ["compound", *[f"{x:.2f}" for x in ANGLE], "bandgap"]:
        raise ValueError("Unexpected angle grid")
    seen = set()
    for row in rows:
        if len(row) != 1703 or row[0] in seen:
            raise ValueError("Duplicate or incomplete pattern")
        x = np.array(row[1:-1], dtype=float)
        if not np.isfinite(x).all() or x.min() < 0:
            raise ValueError("Nonphysical intensity")
        seen.add(row[0])
        yield row[0], x


def simulate(root):
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.core import Composition, Structure

    calc = XRDCalculator(wavelength=WAVELENGTH, symprec=0)
    work = root / "powder"
    work.mkdir(exist_ok=True, parents=True)
    with ZipFile(source(root)) as z:
        names = z.namelist()
        for i, (formula, _) in enumerate(patterns(z)):
            path = work / f"{i:04d}.json"
            if path.exists():
                if json.loads(path.read_bytes())["name"] != formula:
                    raise ValueError("Input order changed")
                continue
            src = BASE + "cif_files/" + formula + ".cif"
            entry = dict(name=formula)
            try:
                if src not in names:
                    raise ValueError("Missing CIF")
                with warnings.catch_warnings(record=True) as caught:
                    cell = Structure.from_str(z.read(src).decode(), fmt="cif")
                    if not cell.composition.fractional_composition.almost_equals(
                        Composition(formula).fractional_composition, rtol=1e-4, atol=1e-5
                    ):
                        raise ValueError("Composition mismatch")
                    result = calc.get_pattern(cell, two_theta_range=(5, 90))
                entry.update(
                    n=len(cell),
                    warnings=len(caught),
                    angle=result.x.tolist(),
                    intensity=result.y.tolist(),
                )
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                RuntimeError,
                ZeroDivisionError,
            ) as ex:
                entry["error"] = str(ex)[:110]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(entry, allow_nan=False) + "\n")
            tmp.replace(path)
            if i % 100 == 0:
                print("Recomputed", i, formula, entry.get("error", "ok"), flush=True)


def peaks(x, cutoff=0.01, limit=28):
    """Up to 28 maxima, quantized on the source 0.05° grid."""
    idx = (
        np.flatnonzero((x[1:-1] >= cutoff * x.max()) & (x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:])) + 1
    )
    inds = np.sort(idx[np.argsort(-x[idx], kind="stable")[:limit]])
    return np.column_stack((inds, np.rint(x[inds] / x.max() * 255))).astype(int).ravel().tolist()


def project(entry, width=0.037):
    # Deposit each line on a narrow Gaussian and sample the same grid as the file.
    centers = (np.array(entry["angle"]) - 5) / 0.05
    amp = np.asarray(entry["intensity"])
    idx = np.rint(centers[:, None]).astype(int) + np.arange(-5, 6)
    ok = (idx >= 0) & (idx < len(ANGLE))
    w = np.exp(-0.5 * ((idx - centers[:, None]) * 0.05 / width) ** 2) * amp[:, None]
    return np.bincount(idx[ok], weights=w[ok], minlength=len(ANGLE))


def build(root):
    retained = []
    excluded = {}
    correlation = []
    issues = {}
    samples = {}
    with ZipFile(source(root)) as z:
        for i, (name, x) in enumerate(patterns(z)):
            record = json.loads((root / "powder" / f"{i:04d}.json").read_bytes())
            if record["name"] != name:
                raise ValueError("Different source order")
            reason = record.get("error")
            if not reason and (x.max() == 0 or len(record["angle"]) == 0):
                reason = "Empty spectrum"
            if reason:
                excluded[name] = reason
                continue
            y = project(record)
            corr = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
            if not np.isfinite(corr):
                raise ValueError(name)
            correlation.append(corr)
            if record.get("warnings"):
                issues[name] = record["warnings"]
            if corr < 0.90:
                excluded[name] = "Recalculation cosine below 0.90"
                continue
            p = peaks(y)
            if len(p) < 6:
                excluded[name] = "Fewer than three resolved maxima"
                continue
            retained.append([name, round(corr, 5), p])
            if name in (
                "GaN",
                "CdTe",
                "ZnO",
                "SiC",
                "AlN",
                "InP",
                "Cu2O",
                "GeSe2",
                "MoS2",
                "Ag2BBr",
            ):
                samples[name] = np.rint(x / x.max() * 10000).astype(int).tolist()
    report = dict(
        doi="10.5281/zenodo.20777921",
        sha256=SHA,
        wavelength=WAVELENGTH,
        rows=i + 1,
        reference=retained,
        excluded=excluded,
        warnings=issues,
        samples=samples,
        recomputed=len(correlation),
        percentiles=np.percentile(correlation, [0, 5, 25, 50, 75, 95, 100]).tolist(),
    )
    if not retained or len(retained) + len(excluded) != i + 1:
        raise ValueError("Unexpected screening count")
    print(len(retained), len(correlation), report["percentiles"], list(samples), flush=True)
    (ATLAS / "powder.json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--simulate", action="store_true")
    a = p.parse_args()
    if a.simulate:
        simulate(a.root)
    build(a.root)

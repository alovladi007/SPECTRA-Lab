"""Test cross-terminal regressions on transistor layouts left out of fitting.

Input is either the archived SKY130 benchmark or a predeclared local manifest.
Keep all files with the same declared layout together. Fit only at zero body
bias. Evaluate once at a different body voltage. No predicted trace is
subtracted from the source measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from decimal import Decimal
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from research.sky130 import SEED, detrend, parse, junctions
from research.sources import ATLAS
from research.alexandria import digest

VERSION = "1.1"
COLUMNS = ["specimen", "family", "layout", "instrument", "drain_file", "gate_file"]
POLICY = {
    "input_columns": COLUMNS,
    "trim_each_end": 2,
    "polynomial_degree": 2,
    "fit_gate_V": 0,
    "fit_body_V": 0,
    "test_body": "one other value",
    "penalty": 0.05,
    "minimum_distinct_training_layouts": 2,
    "matched_on": [
        "family",
        "instrument",
        "drain_grid",
        "test_body",
        "output_terminal_assignments",
    ],
    "held_out": "whole layout within family",
    "endpoint": "median evaluation drain residual energy reduction across eligible files",
    "control": "roll both test auxiliary channels by floor(n/2) rows",
    "aggregation": "coordinate median within each training layout, then across those layouts",
    "bootstrap": "2000 cluster resamples of held-out layouts, without refitting",
    "seed": SEED,
    "calibration_check": "accept if held-out specimen zero-body conditional gain > 0 before reading other bias",
    "severe_loss": "at least twice the no-prediction squared error at other body bias",
    "phase_check": "count unshifted prediction as strongest only on a unique maximum over all circular lags",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def inputs(root):
    with (root / "manifest.csv").open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Expected " + ",".join(COLUMNS))
        rows = list(reader)
    if not rows or len({r["specimen"] for r in rows}) != len(rows):
        raise ValueError("Supply unique specimen IDs")
    seen = set()
    for r in rows:
        if None in r or any(not v or not v.strip() or v.strip() != v for v in r.values()):
            raise ValueError("Incomplete or ambiguous manifest")
        for col in COLUMNS[-2:]:
            path = (root / r[col]).resolve()
            if (
                Path(r[col]).is_absolute()
                or not path.is_relative_to(root.resolve())
                or path in seen
            ):
                raise ValueError("Nonlocal or duplicate source file")
            seen.add(path)
    return rows


def plan(root):
    records = inputs(root)
    return dict(
        method=POLICY,
        version=VERSION,
        script_sha256=digest(Path(__file__)),
        parser_sha256=digest(Path(__file__).with_name("sky130.py")),
        manifest_sha256=digest(root / "manifest.csv"),
        n=len(records),
    )


def local(root, expected):
    spec = plan(root)
    if spec != expected:
        raise ValueError("Protocol or manifest changed. Check against the original plan.")
    for r in inputs(root):
        files = []
        for col in COLUMNS[-2:]:
            path = (root / r[col]).resolve()
            if (
                not path.is_relative_to(root.resolve())
                or not path.is_file()
                or path.stat().st_size > 1600000
            ):
                raise ValueError("File unavailable or larger than 1.6 MB")
            files.append(path.read_bytes())
        yield r["specimen"], r["family"], r["layout"], r["instrument"], files


def layout_id(path):
    # Aliases such as w0p420u and w0p42u are the same dimension. Omit
    # parallel multiplicity from the key to withhold the whole geometry.
    name = path.split("/")[-1].split("(")[0]
    m = re.fullmatch(r".+_w([0-9p]+)u?_l([0-9p]+)u?_m[0-9]+", name)
    if not m:
        return "unreported"
    return "x".join(format(Decimal(v.replace("p", ".")).normalize(), "f") for v in m.groups())


def benchmark():
    db = json.loads((ATLAS / "sky.json").read_bytes())
    if db["sha256"] != digest(ATLAS / "sky130.zip"):
        raise ValueError("Unexpected archive")
    with ZipFile(ATLAS / "sky130.zip") as z:
        for i, item in enumerate(db["pairs"]):
            path = item["path"]
            files = [z.read(path), z.read(path.replace("IDVD", "IDVG"))]
            if list(map(sha, files)) != item["hashes"]:
                raise ValueError("Unexpected source")
            yield str(i), path.split("/")[-2], layout_id(path), "archive", files


def signals(block):
    raw = np.stack([block[k][2:-2] for k in ("ID", "IB", "IG")], axis=1) * 1e9
    return detrend(raw)


def fit(a):
    z = a[:, 1:]
    scale = np.linalg.norm(z, axis=0)
    if min(scale) < 1e-9:
        return None
    w = z / scale
    return np.linalg.solve(w.T @ w + 0.05 * np.eye(2), w.T @ a[:, 0]) / scale


def gain(z, weights, offset=0):
    target = z[:, 0]
    error = target - np.roll(z[:, 1:], offset, axis=0) @ weights
    return float(1 - error @ error / (target @ target))


def records(samples):
    groups = defaultdict(list)
    excluded = Counter()
    seen = set()
    checks = []
    for specimen, family, layout, instrument, files in samples:
        h = list(map(sha, files))
        if seen.intersection(h) or h[0] == h[1]:
            raise ValueError("Repeated source data")
        seen.update(h)
        checks.append(h)
        d, g = [b.decode("ascii") for b in files]
        output = parse(d, "VD")
        transfer = parse(g, "VG")
        if not junctions(output, "VD").keys() & junctions(transfer, "VG").keys():
            raise ValueError("Sweep pair has no common bias")
        units = tuple(
            sorted(
                (v.split()[0], v.split()[4])
                for v in d.split("END_HEADER")[0].splitlines()
                if len(v.split()) >= 6 and v.split()[1] == "V"
            )
        )
        if not {"VG", "VD", "VB", "VS"}.issubset({v[0] for v in units}):
            raise ValueError("Missing measurement channel assignment")
        zero = [r for r in output if r["VG"] == 0 and r["VB"] == 0]
        second = [r for r in output if r["VG"] == 0 and r["VB"] != 0]
        if layout == "unreported":
            excluded["unreported_layout"] += 1
            continue
        if len(zero) != 1 or len(second) != 1:
            excluded["bias_pair_unavailable"] += 1
            continue
        a, b = zero[0], second[0]
        if "IB" not in a or "IB" not in b or not np.array_equal(a["VD"], b["VD"]):
            excluded["unsupported_auxiliary_or_grid"] += 1
            continue
        reference = signals(a)
        weights = fit(reference)
        test = signals(b)
        if weights is None or np.linalg.norm(test[:, 0]) < 1e-9:
            excluded["flat_signal"] += 1
            continue
        key = (family, instrument, tuple(a["VD"]), b["VB"], units)
        groups[key].append((specimen, layout, weights, test, reference))
    return groups, excluded, sha(json.dumps(checks, separators=(",", ":")).encode())


def screen(reference, model):
    """Assess a locked coefficient vector on a separate zero-body measurement."""
    if np.linalg.norm(reference[:, 0]) < 1e-9:
        return None
    return gain(reference, model)


def strongest(z, model):
    """Describe alignment without fitting a new amplitude or a time delay."""
    p = z[:, 1:] @ model
    scores = np.fft.irfft(np.fft.rfft(z[:, 0]) * np.fft.rfft(p).conj(), n=len(p))
    scale = np.linalg.norm(p) * np.linalg.norm(z[:, 0])
    if scale <= 0 or not np.isfinite(scale):
        return False
    return bool(scores[0] > scores[1:].max() + 1e-10 * scale)


def diagnostic(rows):
    groups = {}
    for name, keep in [
        ("all", lambda r: True),
        ("passes", lambda r: r["calibration"] is not None and r["calibration"] > 0),
        ("flagged", lambda r: r["calibration"] is None or r["calibration"] <= 0),
    ]:
        cohort = [r for r in rows if keep(r)]
        groups[name] = dict(
            n=len(cohort),
            improved=sum(r["gain"] > 0 for r in cohort),
            severe=sum(r["gain"] <= -1 for r in cohort),
            zero_peak=sum(r["zero_peak"] for r in cohort),
            expected_peak=sum(1 / r["lags"] for r in cohort),
            worst_ratio=max((1 - r["gain"] for r in cohort), default=None),
            median_gain=float(np.median([r["gain"] for r in cohort])) if cohort else None,
        )
    return groups


def predict(groups, excluded, group_length=False):
    rows = []
    for key, group in groups.items():
        family = key[0]
        by_layout = defaultdict(list)
        for _, layout, w, _, _ in group:
            by_layout[layout].append(w)
        centers = {k: np.median(v, axis=0) for k, v in by_layout.items()}
        for specimen, layout, own, z, cal in group:
            train = [
                v
                for k, v in centers.items()
                if k != layout and (not group_length or k.split("x")[-1] != layout.split("x")[-1])
            ]
            if len(train) < POLICY["minimum_distinct_training_layouts"]:
                excluded["too_few_other_layouts"] += 1
                continue
            model = np.median(train, axis=0)
            rows.append(
                dict(
                    specimen=specimen,
                    layout=layout,
                    family=family,
                    other_layouts=len(train),
                    coefficients=model.tolist(),
                    calibration=screen(cal, model),
                    zero_peak=strongest(z, model),
                    lags=len(z),
                    gain=gain(z, model),
                    roll=gain(z, model, len(z) // 2),
                    own=gain(z, own),
                )
            )
    return rows


def metrics(rows):
    def values(k):
        return float(np.median([r[k] for r in rows]))

    return dict(
        n=len(rows),
        layouts=len({(r["family"], r["layout"]) for r in rows}),
        gain=values("gain"),
        control=values("roll"),
        own=values("own"),
        improved=sum(r["gain"] > 0 for r in rows),
    )


def clustered(rows):
    clusters = defaultdict(list)
    for r in rows:
        clusters[r["family"], r["layout"]].append(r["gain"])
    if len(clusters) < 10:
        return None
    samples = list(clusters.values())
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(2000):
        estimates.append(
            np.median(
                [x for i in rng.integers(len(samples), size=len(samples)) for x in samples[i]]
            )
        )
    return np.percentile(estimates, [2.5, 97.5]).tolist()


def evaluate(samples):
    groups, out, checksum = records(samples)
    results = predict(groups, out)
    families = sorted({r["family"] for r in results})
    report = dict(
        policy=POLICY,
        version=VERSION,
        source_fingerprint=checksum,
        excluded=dict(out),
        status="scored" if results else "insufficient_data",
        overall=metrics(results) if results else None,
        diagnostic=diagnostic(results),
        interval=clustered(results),
        families={k: metrics([r for r in results if r["family"] == k]) for k in families},
    )
    return report, results


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="stage", required=True)
    s.add_parser("benchmark")
    a = s.add_parser("plan")
    a.add_argument("root", type=Path)
    a.add_argument("protocol", type=Path)
    b = s.add_parser("evaluate")
    b.add_argument("root", type=Path)
    b.add_argument("protocol", type=Path)
    b.add_argument("report", type=Path)
    a = p.parse_args()
    if a.stage == "plan":
        write(a.protocol, plan(a.root))
        print("Protocol SHA-256", digest(a.protocol))
        return
    if a.stage == "benchmark":
        report, results = evaluate(benchmark())
        by_group, omitted, _ = records(benchmark())
        across_lengths = predict(by_group, omitted, True)
        report["length_sensitivity"] = dict(
            overall=metrics(across_lengths),
            excluded=dict(omitted),
            diagnostic=diagnostic(across_lengths),
        )
        report["records"] = results
        report["sky_sha256"] = digest(ATLAS / "sky.json")
        (ATLAS / "sky_transfer.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )
    else:
        report, _ = evaluate(local(a.root, json.loads(a.protocol.read_text())))
        report["protocol_sha256"] = digest(a.protocol)
        # No filenames, specimen IDs, raw traces, layout or instrument codes.
        # Family labels are retained, so use non-sensitive family codes.
        write(a.report, report)
    print(report["overall"], report["interval"], report["excluded"])


if __name__ == "__main__":
    main()

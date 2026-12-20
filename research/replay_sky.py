"""Independently reconstruct a terminal report from the SKY130 archive or two local MDM files."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from research.alexandria import digest
from research.replay_numeric import check, compare
from research.replay_screen import equal
from research.sky130 import REV, detrend, junctions, parse
from research.sources import ATLAS

ARCHIVE_SHA256 = "fe7319e3716adc2b20679384f24d3d64e7b75fae4ae006fefc9d7d388c81d26e"
UNITS = "V, A for terminal currents. Residuals and predictions in nA."
SETTINGS = dict(trimEachEnd=2, polynomialDegree=2, ridge=0.05)


def release():
    atlas = json.loads((ATLAS / "sky.json").read_bytes())
    check(atlas["revision"] == REV, "Unexpected SKY130 revision")
    path = ATLAS / "sky130.zip"
    check(digest(path) == ARCHIVE_SHA256 == atlas["sha256"], "SKY130 archive mismatch")
    pairs = {r["path"]: r["hashes"] for r in atlas["pairs"]}
    check(len(pairs) == len(atlas["pairs"]) == 518, "Unexpected measurement pairs")
    return pairs


def read_source(report, drain, gate):
    source = report["source"]
    if source == "Local IC-CAP files":
        check(drain is not None and gate is not None, "Local replay requires --drain and --gate")
        check("fileSha256" in report, "Re-export with file hashes enabled")
        check(max(drain.stat().st_size, gate.stat().st_size) <= 1600000, "Oversize input")
        raw = [drain.read_bytes(), gate.read_bytes()]
        hashes = report["fileSha256"]
    else:
        check(drain is None and gate is None, "Archive replay does not take local sweeps")
        check(isinstance(source, dict) and "fileSha256" not in report, "Unexpected source")
        name = source["path"]
        pairs = release()
        check(isinstance(name, str) and name in pairs, "Unknown measurement pair")
        hashes = pairs[name]
        check(source == dict(path=name, revision=REV, sha256=hashes), "Source metadata mismatch")
        with ZipFile(ATLAS / "sky130.zip") as z:
            raw = [z.read(name), z.read(name.replace("IDVD", "IDVG"))]
    check([sha256(b).hexdigest() for b in raw] == hashes, "File SHA-256 mismatch")
    return [b.decode("utf-8") for b in raw]


def measure(files):
    output = parse(files[0], "VD")
    transfer = parse(files[1], "VG")
    d, g = junctions(output, "VD"), junctions(transfer, "VG")
    intersections = []
    for key, current in d.items():
        if key in g:
            vb, vg, vd = map(float, key)
            intersections.append(
                dict(
                    vb=vb,
                    vg=vg,
                    vd=vd,
                    output=current,
                    transfer=g[key],
                    difference=current - g[key],
                )
            )
    check(intersections, "No common voltage tuples")

    def block(row, axis):
        return dict(
            axis=axis,
            body=row["VB"],
            held=row["VG" if axis == "VD" else "VD"],
            v=row[axis].tolist(),
            ID=row["ID"].tolist(),
            IG=row["IG"].tolist(),
            IB=row["IB"].tolist() if "IB" in row else None,
        )

    return dict(
        output=[block(b, "VD") for b in output],
        transfer=[block(b, "VG") for b in transfer],
        intersections=intersections,
        points=len(d) + len(g),
    )


def analyze(block):
    channels = [k for k in ("ID", "IG", "IB") if block[k] is not None]
    raw = np.column_stack([block[k][2:-2] for k in channels]) * 1e9
    traces = detrend(raw)
    peaks = []
    for power in (abs(np.fft.rfft(traces, axis=0)[1:]) ** 2).T:
        if power.sum() < 1e-20:
            peaks.append(None)
            continue
        share = power / power.sum()
        peaks.append(
            dict(k=int(np.argmax(share)) + 1, share=float(share.max()), power=share.tolist())
        )
    prediction = None
    if len(channels) == 3:
        mid = len(raw) // 2
        train, test = detrend(raw[:mid]), detrend(raw[mid:])
        scale = np.linalg.norm(train[:, 1:], axis=0)
        held = test[:, 0]
        if min(*scale, np.linalg.norm(held)) >= 1e-9:
            x = train[:, 1:] / scale
            weights = np.linalg.solve(x.T @ x + 0.05 * np.eye(2), x.T @ train[:, 0]) / scale
            predicted = test[:, 1:] @ weights
            error = held - predicted
            prediction = dict(
                gain=float(1 - (error @ error) / (held @ held)),
                predicted=predicted.tolist(),
                held=held.tolist(),
                gateWeight=float(weights[0]),
                bodyWeight=float(weights[1]),
            )
    return dict(
        traces=traces.T.tolist(),
        rms=np.sqrt(np.mean(traces**2, axis=0)).tolist(),
        peaks=peaks,
        prediction=prediction,
    )


def replay(report, drain=None, gate=None):
    check(equal(report["settings"], SETTINGS) and report["units"] == UNITS, "Analysis settings")
    measurements = measure(read_source(report, drain, gate))
    # Compare raw amperes exactly. A tolerance intended for derived nA signals
    # could hide an entire low-current channel if applied to the source values.
    for key, value in measurements.items():
        check(equal(report[key], value), "Source data mismatch: " + key)
    i = report["selected"]
    check(type(i) is int and 0 <= i < len(measurements["output"]), "Invalid sweep number")
    expected = analyze(measurements["output"][i])
    compare("analysis", report["analysis"], expected)
    return measurements["points"], len(measurements["intersections"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--drain", type=Path)
    parser.add_argument("--gate", type=Path)
    args = parser.parse_args()
    try:
        n, common = replay(json.loads(args.report.read_bytes()), args.drain, args.gate)
        print(f"Verified {n:,} bias points, {common:,} exact matches and the selected sweep")
    except (OSError, KeyError, TypeError, OverflowError, ValueError, BadZipFile) as error:
        parser.error(str(error))

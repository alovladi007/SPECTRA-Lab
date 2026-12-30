"""Verify an exported MOS comparison and optionally cross-check its original source."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby
import math
from pathlib import Path
import re
import sys

from .replay_numeric import check, read_json
from .tcad import replay as replay_simulation

# Area-normalized headers followed by total capacitances scaled to pF.
DENSITY = {"cap_F_m2": 1.0, "cap_fF_um2": 1e-3, "cap_uF_cm2": 1e-2, "cap_nF_cm2": 1e-5}
TOTAL = {"cap_pF": 1.0, "cap_nF": 1e3, "cap_fF": 1e-3, "cap_F": 1e12}
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
CONDITIONS = (
    "Quasi-static C–V at 300 K. Conditions supplied by the user and not independently verified."
)
LIMITATIONS = (
    "Ideal equilibrium model. No hysteresis, traps, parasitics or frequency response. "
    "Descriptive comparison only. No calibration or independent device validation."
)
METHOD = {
    "interpolation": (
        "Piecewise linear on the simulated gate-voltage grid. No extrapolation. "
        "Caution if either bracketing node reaches the Boltzmann warning threshold."
    ),
    "sweeps": (
        "Acquisition order. Labeled runs or inferred changes of direction. At an inferred "
        "reversal the first turning sample stays with the incoming sweep and repeats start the return."
    ),
    "residual": "Input minus simulated capacitance per area in F/m².",
    "statistics": (
        "Separate sweeps. Each distinct in-domain bias gets one vote using its mean residual. "
        "Nonpositive readings are retained. No fit or uncertainty weights."
    ),
}


def _number(text):
    check(DECIMAL.fullmatch(text), "decimal value")
    value = float(text)
    check(math.isfinite(value), "nonfinite input")
    check(value or not re.search(r"[1-9]", text.lower().split("e")[0]), "decimal underflow")
    return value


def _columns(csv, area):
    check(isinstance(csv, str) and len(csv.encode()) <= 512 * 1024, "CSV size")
    lines = csv.removeprefix("\ufeff").split("\n")
    if lines[-1] == "":
        lines.pop()
    check(2 <= len(lines) <= 5001, "CSV rows")
    headers = [t.strip() for t in lines[0].split(",")]
    check(len(headers) in (2, 3) and headers[2:] in ([], ["sweep"]), "CSV columns")
    voltage, cap = headers[:2]
    check(voltage in ("gate_V", "gate_mV") and cap in DENSITY | TOTAL, "header units")
    if cap in TOTAL:
        check(type(area) in (int, float) and math.isfinite(area) and area > 0, "active area")
        scale = TOTAL[cap] / area
    else:
        check(area is None, "area-normalized data already contain the area conversion")
        scale = DENSITY[cap]
    check(0 < scale < math.inf, "conversion")
    rows = []
    for i, line in enumerate(lines[1:], 2):
        fields = [t.strip() for t in line.split(",")]
        check(len(fields) == len(headers), f"row {i}")
        label = fields[2] if len(fields) == 3 else None
        check(label in (None, "forward", "reverse"), f"row {i} label")
        raw_v, raw_cap = map(_number, fields[:2])
        x = raw_v / (1000 if voltage == "gate_mV" else 1)
        y = raw_cap * scale
        check(math.isfinite(y * 5000 * 1000), "reading outside range")
        check((not raw_cap or y) and (not raw_v or x), "unit underflow")
        rows.append(dict(line=i, gateV=x, measured_F_m2=y, label=label))
    return dict(
        voltage=voltage,
        capacitance=cap,
        area_um2=area,
        factorTo_F_m2=scale,
        sweepLabels=len(headers) == 3,
    ), rows


def _segments(rows):
    """Find sweep boundaries from nonzero differences, keeping the first turning point."""
    if rows[0]["label"]:
        for direction, run in groupby(rows, key=lambda r: r["label"]):
            span = list(run)
            voltages = [r["gateV"] for r in span]
            check(voltages == sorted(voltages, reverse=direction == "reverse"), "sweep direction")
            yield direction, span
        return
    start, previous_sign, last_step = 0, 0, 0
    for i, (first, second) in enumerate(zip(rows, rows[1:]), 1):
        if first["gateV"] == second["gateV"]:
            continue
        sign = 1 if first["gateV"] < second["gateV"] else -1
        if previous_sign and previous_sign != sign:
            stop = last_step + 1
            yield ("forward" if previous_sign > 0 else "reverse"), rows[start:stop]
            start = stop
        previous_sign, last_step = sign, i
    yield {1: "forward", -1: "reverse", 0: "constant"}[previous_sign], rows[start:]


def _estimate(x, curve, grid, threshold):
    if not grid[0] <= x <= grid[-1]:
        return None
    j = bisect_left(grid, x)
    # Only snap within the domain, in the same few-ulp window as the export.
    eps = 4 * sys.float_info.epsilon * max(1, abs(x))
    closest = min((max(0, j - 1), j), key=lambda i: abs(grid[i] - x))
    if abs(grid[closest] - x) <= eps:
        i = j = closest
        y = curve[j]["cap_F_m2"]
    else:
        i = j - 1
        factor = (x - grid[i]) / (grid[j] - grid[i])
        left, right = curve[i]["cap_F_m2"], curve[j]["cap_F_m2"]
        y = left + factor * (right - left)
    return dict(
        simulated_F_m2=y,
        bracket_V=[grid[i], grid[j]],
        caution=max(curve[i]["occupancy"], curve[j]["occupancy"]) >= threshold,
    )


def _summary(direction, readings, curve, grid, threshold):
    counts = Counter(row["gateV"] for row in readings)
    errors = defaultdict(list)
    rows = []
    for row in readings:
        x = row["gateV"]
        prediction = _estimate(x, curve, grid, threshold)
        diff = None
        if prediction:
            diff = row["measured_F_m2"] - prediction["simulated_F_m2"]
            errors[x].append(diff)
        rows.append(dict(row, repeats=counts[x], estimate=prediction, residual_F_m2=diff))
    matched = sum(len(values) for values in errors.values())
    stats = None
    if errors:
        # Use the acquisition order and divide before accumulating to retain
        # the file format's rounding behavior for cancelling signed readings.
        means = []
        for values in errors.values():
            total = 0.0
            for e in values:
                total += e / len(values)
            means.append(total)
        n = len(means)
        bias = absolute = 0.0
        for value in means:
            bias += value
            absolute += abs(value)
        stats = dict(
            distinctBiases=n,
            mean_F_m2=bias / n,
            mae_F_m2=absolute / n,
            rmse_F_m2=math.hypot(*means) / math.sqrt(n),
            maxAbs_F_m2=max(map(abs, means)),
        )
    return dict(
        direction=direction,
        range_V=[min(counts), max(counts)],
        matchedRange_V=[min(errors), max(errors)] if errors else None,
        matchedRows=matched,
        outsideRows=len(rows) - matched,
        repeatedRows=sum(n for n in counts.values() if n > 1),
        nonpositiveRows=sum(row["measured_F_m2"] <= 0 for row in rows),
        cautionRows=sum(row["estimate"]["caution"] for row in rows if row["estimate"]),
        stats=stats,
        rows=rows,
    )


def _match(actual, expected, path="comparison"):
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), path + " fields")
        for key, value in expected.items():
            _match(actual[key], value, path + "." + key)
    elif isinstance(expected, list):
        check(isinstance(actual, list) and len(actual) == len(expected), path + " length")
        for i, value in enumerate(expected):
            _match(actual[i], value, f"{path}[{i}]")
    elif isinstance(expected, float):
        # Hypot is implemented differently by Chromium and Python.
        check(
            type(actual) in (float, int)
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=5e-13, abs_tol=0.0),
            path,
        )
    else:
        check(type(actual) is type(expected) and actual == expected, path)


def reconstruct(csv, area, simulation):
    units, rows = _columns(csv, area)
    curve = simulation["sweep"]["rows"]
    grid = [row["gateV"] for row in curve]
    parts = list(_segments(rows))
    check(len(parts) <= 128, "too many sweeps")
    return dict(
        units=units,
        domain_V=[grid[0], grid[-1]],
        sweeps=[
            _summary(direction, group, curve, grid, simulation["caution"])
            for direction, group in parts
        ],
    )


def replay(packet, *, original=None, area_um2=None):
    """Compare individual readings and aggregates. No source filenames are opened."""
    fields = {"schema", "input", "simulation", "method", "limitations", "comparison"}
    check(isinstance(packet, dict) and set(packet) == fields, "comparison fields")
    check(packet["schema"] == "spectra.mos-comparison.v1", "comparison schema")
    check(packet["method"] == METHOD and packet["limitations"] == LIMITATIONS, "method or scope")
    source = packet["input"]
    check(
        isinstance(source, dict)
        and set(source) == {"csv", "filename", "origin", "declaredConditions"},
        "input fields",
    )
    check(source["declaredConditions"] == CONDITIONS, "measurement conditions")
    from_file = source["filename"] is not None
    check(not from_file or isinstance(source["filename"], str), "filename")
    check(source["origin"] == ("local CSV file" if from_file else "pasted CSV"), "origin")
    text = source["csv"]
    check(isinstance(text, str), "expected CSV text")
    if original is not None:
        check(original.decode("utf-8-sig") == text.removeprefix("\ufeff"), "original CSV mismatch")
    actual = packet["comparison"]
    check(isinstance(actual, dict) and isinstance(actual.get("units"), dict), "comparison units")
    declared = actual["units"].get("area_um2")
    if area_um2 is not None:
        check(
            type(area_um2) in (int, float)
            and math.isfinite(area_um2)
            and area_um2 > 0
            and declared == area_um2,
            "original gate area mismatch",
        )
    simulation = packet["simulation"]
    replay_simulation(simulation)
    expected = reconstruct(text, declared, simulation)
    _match(actual, expected)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--csv", type=Path, help="Original UTF-8 file for an independent text check"
    )
    parser.add_argument(
        "--area-um2", type=float, help="Known active gate area for total capacitance"
    )
    args = parser.parse_args()
    try:
        check(args.report.stat().st_size <= 16 * 1024 * 1024, "report exceeds 16 MiB")
        original = None
        if args.csv:
            check(args.csv.stat().st_size <= 512 * 1024, "CSV exceeds 512 KiB")
            original = args.csv.read_bytes()
        result = replay(
            read_json(args.report.read_bytes()), original=original, area_um2=args.area_um2
        )
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print("Verified MOS simulation, unit conversions, sweeps, interpolation and residuals.")
    print("Original CSV checked." if original is not None else "Used embedded CSV only.")
    if result["units"]["area_um2"] is not None:
        print("Gate area checked." if args.area_um2 is not None else "Used embedded gate area.")
    print(
        len(result["sweeps"]),
        "sweeps,",
        sum(p["matchedRows"] for p in result["sweeps"]),
        "matched readings,",
        sum(p["outsideRows"] for p in result["sweeps"]),
        "outside range.",
    )


if __name__ == "__main__":
    main()

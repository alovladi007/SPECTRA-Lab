"""Preserve measured SKY130 IC-CAP pairs and test cross-terminal residual structure.

The independent variable is acquisition row. Neither wall time nor frequency
in hertz is available. No currents are corrected and no cause is assumed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from research.alexandria import digest
from research.sources import ATLAS

REV = "1f7214f2f81a0629303947a07e1ec00a28ae8a33"
BASE = "sky130_fd_pr/cells/"
SEED = 643821


def parse(text, axis):
    parts = text.split("BEGIN_DB")
    records = []
    if len(text) > 1600000 or not 2 <= len(parts) <= 101:
        raise ValueError("Expected up to 1.6 MB and 1–100 data blocks")
    if not parts[0].strip().endswith("END_HEADER"):
        raise ValueError("Expected IC-CAP header and data")
    for raw in parts[1:]:
        before, sep, block = raw.partition("#")
        lines = [l.split() for l in before.splitlines() if l.strip()]
        if not sep or not all(len(g) == 3 and g[0] == "ICCAP_VAR" for g in lines):
            raise ValueError("Invalid constants")
        bias = {k: float(v) for _, k, v in lines}
        if (
            len(bias) != len(lines)
            or set(bias) - {"SUB"} != {"VS", "VB", "VD" if axis == "VG" else "VG"}
            or bias["VS"] != 0
            or bias.get("SUB", 0) != 0
        ):
            raise ValueError("Unsupported terminal assignment")
        if not block.strip().endswith("END_DB"):
            raise ValueError("Incomplete data block")
        lines = [line for line in block.strip().splitlines() if line.strip()]
        if len(lines) < 2 or lines[-1].strip() != "END_DB" or not lines[0].split():
            raise ValueError("Expected a table and block terminator")
        header, *points = lines[:-1]
        cols = header.split()
        if (
            cols[0] != axis
            or set(cols[1:]) not in ({"ID", "IG", "IB"}, {"ID", "IG"})
            or len(set(cols)) != len(cols)
        ):
            raise ValueError("Unsupported channels")
        if not 16 <= len(points) <= 4096:
            raise ValueError("Expected 16–4096 points")
        values = np.asarray([l.split() for l in points], dtype=float)
        if (
            values.ndim != 2
            or values.shape[1] != len(cols)
            or not np.isfinite(values).all()
            or not np.isfinite(list(bias.values())).all()
        ):
            raise ValueError("Nonfinite measurement")
        v = values[:, 0]
        if np.max(np.abs(values)) > 1e5 or max(map(abs, bias.values())) > 1e5:
            raise ValueError("Instrument range exceeded")
        steps = np.diff(v)
        if not (np.all(steps > 0) or np.all(steps < 0)) or not np.allclose(
            steps, steps[0], rtol=0, atol=1e-9
        ):
            raise ValueError("Expected regular samples")
        records.append({**bias, **dict(zip(cols, values.T))})
    return records


def junctions(records, axis):
    table = {}
    for block in records:
        fixed = block["VD" if axis == "VG" else "VG"]
        for x, value in zip(block[axis], block["ID"]):
            key = (block["VB"], x, fixed) if axis == "VG" else (block["VB"], fixed, x)
            if key in table:
                raise ValueError("Duplicate bias in a measurement")
            table[key] = float(value)
    return table


def detrend(x, degree=2):
    m = np.linspace(-1, 1, len(x))
    design = np.vander(m, degree + 1)
    return x - design @ np.linalg.lstsq(design, x, rcond=None)[0]


def modes(block, trim=2, degree=2):
    channels = ["ID", "IG"] + (["IB"] if "IB" in block else [])
    raw = np.array([block[k][trim : len(block[k]) - trim] for k in channels]).T * 1e9
    y = detrend(raw, degree)
    power = np.abs(np.fft.rfft(y, axis=0)[1:]) ** 2
    if np.min(power.sum(0)) <= 1e-20:
        return None
    power /= power.sum(0)
    k = power.argmax(0) + 1
    return dict(
        n=len(raw), k=k.tolist(), share=power.max(0).tolist(), rms=np.sqrt((y * y).mean(0)).tolist()
    )


def halves(block, trim=2, degree=2):
    # Separate fits in each half. Learn the body-to-drain coefficient on
    # the first half. Evaluate it on residuals from the remaining samples.
    raw = np.stack([block[t][trim:-trim] for t in ["ID", "IB", "IG"]], axis=1) * 1e9
    a = len(raw) // 2
    return detrend(raw[:a], degree), detrend(raw[a:], degree)


def predict(splits, control):
    x, y = splits
    t, u = control
    if x.shape != t.shape or y.shape != u.shape:
        raise ValueError("Incompatible controls")
    features = t[:, 1:]
    scale = np.sqrt((features * features).sum(0))
    if min(scale) < 1e-9 or np.linalg.norm(y[:, 0]) < 1e-9:
        return None
    weights = np.linalg.solve(
        (features / scale).T @ (features / scale) + 0.05 * np.eye(2), (features / scale).T @ x[:, 0]
    )
    pred = (u[:, 1:] / scale) @ weights
    return float(1 - ((y[:, 0] - pred) ** 2).sum() / (y[:, 0] ** 2).sum())


def summary(groups, seed=SEED):
    # Permute only within family, exact voltage grid, body bias and voltage
    # source/measurement unit assignment. Singletons lack a matched control.
    grouped = [v for v in groups.values() if len(v) > 1]
    rows = [r for g in grouped for r in g]
    if not rows:
        raise ValueError("No matched groups")
    rng = np.random.default_rng(seed)
    obs = np.asarray([v[0]["k"] for v in rows])

    def criterion(a, b, c):
        return (a == b) & (b == c)

    matched = criterion(*obs.T)
    # Keep the body and gate paired in both real and shuffled comparisons.
    simulated = np.zeros(1999, dtype=int)
    expected = 0
    for group in grouped:
        d, g, b = np.asarray([v[0]["k"] for v in group]).T
        equal = criterion(d[:, None], g[None, :], b[None, :])
        expected += (equal.sum() - np.trace(equal)) / (len(d) - 1)
        idx = rng.random((len(simulated), len(d))).argsort(1)
        simulated += equal[np.arange(len(d)), idx].sum(1)
    true = []
    false = []
    for group in grouped:
        for i, (_, split) in enumerate(group):
            own = predict(split, split)
            wrong = predict(split, group[(i + 1) % len(group)][1])
            if own is not None and wrong is not None:
                true.append(own)
                false.append(wrong)
    return dict(
        total=sum(map(len, groups.values())),
        n=len(rows),
        strata=len(grouped),
        same=int(matched.sum()),
        expected=float(expected),
        above=int((simulated >= matched.sum()).sum()),
        replicates=len(simulated),
        permuted95=float(np.percentile(simulated, 95)),
        predictive_n=len(true),
        median_gain=float(np.median(true)),
        control_gain=float(np.median(false)),
        improved=sum(u > 0 for u in true),
        control_improved=sum(u > 0 for u in false),
    )


def transfer(groups):
    # One pair per output file. Learn on the whole zero-body sweep. Predict
    # the detrended drain current conditional on simultaneous IG and IB at
    # the other body setting. Compare to disjoint, same-stratum files.
    families = defaultdict(list)
    stats = []
    for key, g in groups.items():
        if len(g) < 2:
            continue
        for i, split in enumerate(g):
            actual = predict(split, split)
            alt = predict(split, g[(i + 1) % len(g)])
            if actual is None or alt is None:
                continue
            first, second = split
            # Keep units and slopes from the same file but substitute only
            # the held-out channels from the neighboring file.
            swapped = predict(split, (first, g[(i + 1) % len(g)][1]))
            if swapped is None:
                continue
            rec = [actual, alt, swapped]
            stats.append(rec)
            families[key[0]].append(rec)

    def compact(rows):
        z = np.array(rows)
        return dict(
            n=len(rows), median=np.median(z, axis=0).tolist(), improved=(z[:, 0] > 0).sum().item()
        )

    return dict(
        overall=compact(stats), families={k: compact(v) for k, v in sorted(families.items())}
    )


def add(z, name, content):
    info = zipfile.ZipInfo(name)
    info.external_attr = 0o100644 << 16
    z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)


def run(repo, out=ATLAS):
    if (
        subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        != REV
    ):
        raise ValueError("Use the pinned SKY130 commit")
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "sky130_fd_pr",
            "LICENSE",
            "AUTHORS",
        ],
        check=True,
    )
    files = sorted((repo / BASE).glob("*/*IDVD*.mdm"))
    if len(files) != 518 or len(list((repo / BASE).glob("*/*IDVG*.mdm"))) != 518:
        raise ValueError("Source set differs")
    meta = []
    examples = []
    seen = set()
    tests = {name: defaultdict(list) for name in ["primary", "body", "linear", "trim4", "on"]}
    cross_bias = defaultdict(list)
    crossings = []
    temp = out / "sky130.zip.tmp"
    quantities = Counter()
    with zipfile.ZipFile(temp, "w") as archive:
        for name in ["LICENSE", "AUTHORS"]:
            add(archive, name, (repo / name).read_bytes())
        for f in files:
            path = f.relative_to(repo).as_posix()
            family = f.parent.name
            g = f.with_name(f.name.replace("IDVD", "IDVG"))
            raw = [x.read_bytes() for x in (f, g)]
            for x, content in zip((f, g), raw):
                add(archive, x.relative_to(repo).as_posix(), content)
            out_text, in_text = (x.decode("ascii") for x in raw)
            d = parse(out_text, "VD")
            gate = parse(in_text, "VG")
            units = tuple(
                sorted(
                    (l.split()[0], l.split()[4])
                    for l in out_text.split("END_HEADER")[0].splitlines()
                    if len(l.split()) >= 6 and l.split()[1] == "V"
                )
            )
            low = next(v for v in d if v["VG"] == v["VB"] == 0)
            on = max((v for v in d if v["VB"] == 0), key=lambda x: abs(x["VG"]))
            other = next((v for v in d if v["VB"] != 0 and v["VG"] == 0), None)
            level = modes(low)
            prediction = None
            for key, block, trim, deg in [
                ("primary", low, 2, 2),
                ("body", other, 2, 2),
                ("linear", low, 2, 1),
                ("trim4", low, 4, 2),
                ("on", on, 2, 2),
            ]:
                if block is None or "IB" not in block:
                    continue
                m = modes(block, trim, deg)
                if m is None:
                    continue
                group = (family, tuple(block["VD"]), block["VG"], block["VB"], units)
                split = halves(block, trim, deg)
                tests[key][group].append((m, split))
                if key == "primary":
                    prediction = predict(split, split)
            if (
                other is not None
                and "IB" in low
                and "IB" in other
                and np.array_equal(low["VD"], other["VD"])
            ):
                cross_bias[(family, tuple(low["VD"]), other["VB"], units)].append(
                    tuple(
                        detrend(
                            np.stack([block[t][2:-2] for t in ["ID", "IB", "IG"]], axis=1) * 1e9
                        )
                        for block in (low, other)
                    )
                )
            dd = junctions(d, "VD")
            gg = junctions(gate, "VG")
            shared = sorted(dd.keys() & gg.keys())
            crossings.extend((dd[k], gg[k]) for k in shared)
            for table, axis in [(d, "VD"), (gate, "VG")]:
                quantities["blocks"] += len(table)
                for b in table:
                    quantities["points"] += len(b[axis])
                    quantities["readings"] += len(b[axis]) * (2 + int("IB" in b))
            code = len(meta)
            meta.append(
                dict(
                    path=path,
                    hashes=[hashlib.sha256(x).hexdigest() for x in raw],
                    points=len(dd) + len(gg),
                    crossings=len(shared),
                    modes=level,
                    gain=prediction,
                )
            )
            if (
                family
                in {"nfet_03v3_nvt", "nfet_01v8", "pfet_01v8", "nfet_g5v0d10v5", "pfet_g5v0d10v5"}
                and family not in seen
            ) or code == 316:
                examples.append(dict(id=code, files=[out_text, in_text]))
                seen.add(family)
    tests = {name: summary(grps) for name, grps in tests.items()}
    a, b = np.array(crossings).T
    bands = []
    for lo, hi in [(0, 1e-8), (1e-8, 1e-6), (1e-6, 1e100)]:
        peak = np.maximum(abs(a), abs(b))
        sel = (peak >= lo) & (peak < hi)
        diff = abs(a[sel] - b[sel])
        bands.append(
            dict(
                n=int(sel.sum()),
                sign=int((a[sel] * b[sel] < 0).sum()),
                median_A=float(np.median(diff)),
                median_relative=float(np.median(diff / np.maximum(peak[sel], 1e-30))),
                p95_relative=float(np.percentile(diff / np.maximum(peak[sel], 1e-30), 95)),
            )
        )
    bundle = out / "sky130.zip"
    temp.replace(bundle)
    report = dict(
        transfer=transfer(cross_bias),
        revision=REV,
        sha256=digest(bundle),
        pairs=meta,
        examples=examples,
        counts=quantities,
        results=tests,
        bands=bands,
    )
    (out / "sky.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print(quantities, bands)
    print("transfer", report["transfer"])
    for k, r in tests.items():
        print(k, r)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("repo", type=Path)
    run(cmd.parse_args().repo)

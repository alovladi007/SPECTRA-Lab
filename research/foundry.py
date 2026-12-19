"""Replay the GF180MCU public regression references with ngspice, twice.

No workbook content is executed or interpolated as code. Model libraries and
tables are restricted to fixed filenames and verified before parsing or use.
"""

import argparse
import csv
import gzip
import json
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from research.alexandria import digest
from research.sources import ATLAS

MANIFEST = Path(__file__).with_name("gf180.json")
CORNERS = [25, -40, 125]
GMIN = [1.0e-12, 1.0e-15]


def inputs(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, record in json.loads(MANIFEST.read_text()).items():
        path = root / name
        if not path.exists():
            with urllib.request.urlopen(record["url"], timeout=120) as r, path.open("wb") as out:
                shutil.copyfileobj(r, out)
        if digest(path) != record["sha256"]:
            raise ValueError(f"Unexpected content in {name}")


def unpack(root, device):
    wb = load_workbook(root / f"{device}_iv.nl_out.xlsx", read_only=True, data_only=True)
    rows = list(wb.active.values)
    wb.close()
    dims = [
        r[:2] for r in rows[1:] if isinstance(r[0], (float, int)) and isinstance(r[1], (float, int))
    ]
    n = len(dims) // 3
    if not (dims[:n] == dims[n : 2 * n] == dims[2 * n :] and len(rows[0]) == 22 + 38 * len(dims)):
        raise ValueError(f"Geometry/temperature layout changed for {device}")
    blocks = []
    for column, count, name in [(25, 5, "transfer"), (34, 6, "output")]:
        grid = np.array([x[column] for x in rows[1:] if isinstance(x[column], (float, int))])
        if not np.allclose(np.diff(grid), 0.05):
            raise ValueError("Unexpected sweep grid")
        reference = []
        for i in range(len(dims)):
            j = column + i * 38
            if not np.array_equal([r[j] for r in rows[1 : 1 + len(grid)]], grid):
                raise ValueError("Sweep order changed")
            biases = [float(s.split("=")[-1]) for s in rows[0][j + 1 : j + 1 + count]]
            if i == 0:
                controls = biases
            if biases != controls:
                raise ValueError("Different secondary sweeps")
            a = np.array([r[j + 1 : j + 1 + count] for r in rows[1 : 1 + len(grid)]], float).T
            if not np.isfinite(a).all():
                raise ValueError("Non-finite reference current")
            reference.append(a)
        blocks.append((name, grid, controls, np.array(reference).reshape(3, n, count, len(grid))))
    return dims[:n], blocks


def deck(device, temperature, dims, blocks, gmin):
    sign = -1 if device.startswith("p") else 1
    lines = [
        "* SPECTRA GF180MCU regression",
        ".include design.ngspice",
        ".lib sm141064.ngspice typical",
        f".temp {temperature}",
        f".option gmin={gmin:g} reltol=1e-7 abstol=1e-20 vntol=1e-10 itl1=500",
        f"Vd dn 0 {sign*.05}",
        "Vg gn 0 0",
        "Vb bn 0 0",
    ]
    for i, (w, l) in enumerate(dims):
        area = w * 0.24
        per = 2 * (w + 0.24)
        lines.extend(
            [
                f"Vs{i} dn d{i} 0",
                f"X{i} d{i} gn 0 bn {device} w={w}u l={l}u ad={area:g}p as={area:g}p pd={per:g}u ps={per:g}u",
            ]
        )
    lines += [".control", "set wr_singlescale", "set numdgt=12"]
    currents = " ".join(f"i(Vs{i})" for i in range(len(dims)))
    for name, grid, controls, _ in blocks:
        primary, secondary = ("Vg", "Vb") if name == "transfer" else ("Vd", "Vg")
        for i, bias in enumerate(controls):
            lines += [
                f"alter {secondary} = {bias:g}",
                f"dc {primary} {sign*grid[0]:g} {sign*grid[-1]:g} {sign*.05:g}",
                f"wrdata {name}{i}.dat " + currents,
                "destroy all",
            ]
        lines.append("alter Vb = 0")
    return "\n".join(lines + ["quit", ".endc", ".end", ""])


def simulate(root, exe, device, temp, dims, blocks, gmin):
    sign = -1 if device.startswith("p") else 1
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        shutil.copyfile(root / "sm141064.ngspice", path / "sm141064.ngspice")
        # The default global and mismatch switches both enable random draws.
        # Disable them in the temporary deck so the GMIN comparison is paired.
        control = (root / "design.ngspice").read_text()
        for switch in ("sw_stat_global", "sw_stat_mismatch"):
            marker = f"+  {switch} = 1"
            if control.count(marker) != 1:
                raise ValueError(f"Unrecognized switch {switch}")
            control = control.replace(marker, f"+  {switch} = 0")
        (path / "design.ngspice").write_text(
            "* Modified by SPECTRA: disable process variation and mismatch.\n" + control
        )
        (path / "run.cir").write_text(deck(device, temp, dims, blocks, gmin))
        p = subprocess.run(
            [exe, "-n", "-b", "run.cir"],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        if "error" in (p.stdout + p.stderr).lower():
            raise ValueError((p.stdout + p.stderr)[-2000:])
        result = []
        for name, grid, controls, _ in blocks:
            values = []
            for i in range(len(controls)):
                a = np.loadtxt(path / f"{name}{i}.dat")
                if (
                    a.shape != (len(grid), 1 + len(dims))
                    or not np.allclose(a[:, 0], sign * grid, atol=1.0e-8)
                    or not np.isfinite(a).all()
                ):
                    raise ValueError("Invalid simulated points")
                values.append(sign * a[:, 1:])
            result.append(np.array(values).transpose(2, 0, 1))
        return result


def summary(ref, nominal, small):
    diff = np.abs(nominal - small)
    a = np.abs(ref)
    above = a >= 1.0e-6
    low = (a > 0) & (a < 1.0e-10)

    def med(v):
        return float(np.median(v)) if v.size else None

    def relative(x):
        return med(np.abs(x[above] - ref[above]) / a[above])

    def decades(x):
        return med(np.abs(np.log10(np.maximum(np.abs(x[low]), 1.0e-30) / a[low])))

    return dict(
        n=int(a.size),
        on=int(above.sum()),
        low=int(low.sum()),
        median_on_relative=[relative(x) for x in (nominal, small)],
        median_low_decades=[decades(x) for x in (nominal, small)],
        exceeds_reference=int((diff[low] > a[low]).sum()),
        median_shift=med(diff[low]),
    )


def run(root, exe):
    inputs(root)
    version = subprocess.run([exe, "--version"], capture_output=True, text=True, check=True).stdout
    version = next(line for line in version.splitlines() if "ngspice-" in line).strip("* ")
    data = dict(
        sw_stat_global=0,
        sw_stat_mismatch=0,
        tolerances=dict(reltol=1e-7, abstol=1e-20, vntol=1e-10),
        simulator=version,
        revision="9f992d5a9186d1f7820c58f039c484ad35b2edea",
        manifest=digest(MANIFEST),
        temperatures=CORNERS,
        gmin=GMIN,
        families=[],
    )
    triples = []
    with gzip.open(root / "comparisons.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "temperature_C",
                "width_um",
                "length_um",
                "sweep",
                "Vgs_V",
                "Vds_V",
                "Vbs_V",
                "reference_A",
                "ngspice_1e-12_A",
                "ngspice_1e-15_A",
            ]
        )
        for key in sorted(json.loads(MANIFEST.read_text())):
            if not key.endswith(".xlsx"):
                continue
            device = key.split("_iv.")[0]
            sign = -1 if device.startswith("p") else 1
            dims, blocks = unpack(root, device)
            print(device, len(dims), flush=True)
            sims = [
                [simulate(root, exe, device, temp, dims, blocks, gmin) for temp in CORNERS]
                for gmin in GMIN
            ]
            for t, temp in enumerate(CORNERS):
                check = simulate(root, exe, device, temp, dims, blocks, GMIN[0])
                if any(not np.array_equal(a, b) for a, b in zip(check, sims[0][t])):
                    raise ValueError(f"Nominal simulation is not reproducible for {device}, {temp}")
            family = dict(device=device, dims=dims)
            for j, (name, grid, controls, ref) in enumerate(blocks):
                normal, reduced = [np.stack([sim[j] for sim in g]) for g in sims]
                triples.append(np.vstack([v.flatten() for v in (ref, normal, reduced)]))
                report = summary(ref, normal, reduced)
                print(name, report, flush=True)
                for t, k, b, x in np.ndindex(ref.shape):
                    gate, drain, body = (
                        (sign * grid[x], sign * 0.05, controls[b])
                        if name == "transfer"
                        else (controls[b], sign * grid[x], 0)
                    )
                    writer.writerow(
                        [
                            device,
                            CORNERS[t],
                            *dims[k],
                            name,
                            gate,
                            drain,
                            body,
                            *(sign * a[t, k, b, x] for a in (ref, normal, reduced)),
                        ]
                    )
                # The browser shows zero body bias and the highest-magnitude output bias.
                index = 0 if name == "transfer" else len(controls) - 1
                family[name] = dict(
                    grid=grid.tolist(),
                    bias=controls[index],
                    summary=report,
                    curves=[a[:, :, index, :].tolist() for a in (ref, normal, reduced)],
                )
            data["families"].append(family)
    data["summary"] = summary(*np.hstack(triples))
    print(data["summary"], flush=True)
    (ATLAS / "devices.json").write_text(
        json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--ngspice", default="ngspice")
    args = p.parse_args()
    exe = shutil.which(args.ngspice)
    if not exe:
        p.error("Specify an ngspice executable")
    run(args.root, str(Path(exe).resolve()))

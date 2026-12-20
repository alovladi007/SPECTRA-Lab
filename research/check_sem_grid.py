"""Verify the complete Studio SEM grid with NumPy and reproduce its 40-row summary."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

from research.replay_numeric import check, compare
from research.replay_sem import BLOCKS, TRIMS, analyze, measure, sources

ARCHIVE = Path(__file__).with_name("sem_grid.csv")


def metrics(tracks, model, scale):
    if tracks is None:
        return None
    return dict(
        total=tracks["total"],
        edge=tracks["rawEdge3s"] * scale,
        width=tracks["width3s"] * scale,
        common=tracks["commonRms"] * scale,
        pooledFraction=tracks["pooledFraction"],
        null95=None if tracks["null95"] is None else tracks["null95"] * scale,
        tail=tracks["upperTail"],
        removed=tracks["removed3s"] * scale,
        fraction=model["fraction"],
        withheld=model["withheld"],
        bow=model["pooled"] * scale,
    )


def verify(stream):
    frames, _, _ = sources()
    for dose, (_, image, scale) in frames.items():
        for bright in (True, False):
            for percent in range(35, 66):
                field, m = measure(image, percent / 100, bright)
                for block in BLOCKS:
                    for trim in TRIMS:
                        key = f"{dose} {bright} {percent} {block} {trim}"
                        line = next(stream, None)
                        check(line is not None, "Missing SEM result at " + key)
                        row = json.loads(line)
                        tracks, model = analyze(field, m, block, trim)
                        expected = dict(
                            dose=dose,
                            bright=bright,
                            percent=percent,
                            block=block,
                            trim=trim,
                            vertical=m["vertical"],
                            lines=len(m["edges"]),
                            pitch=m["pitch"] * scale,
                            width=m["meanWidth"] * scale,
                            nominalWidth=m["meanWidth"] * 400 / m["pitch"],
                            blocks=len(tracks["tracked"]) if tracks else 0,
                            measured=metrics(tracks, model, scale),
                        )
                        compare(key, row, expected)
                        yield row
            print(
                f"Verified {dose} mJ/cm², {'bright' if bright else 'dark'}",
                file=sys.stderr,
                flush=True,
            )
    check(next(stream, None) is None, "Unexpected extra SEM results")


def summary(rows):
    grouped = {}
    for r in rows:
        key = (r["dose"], r["bright"], r["trim"])
        setting = (r["percent"], r["block"])
        group = grouped.setdefault(key, {})
        check(setting not in group, "Repeated SEM setting")
        group[setting] = r
    table = []
    for (dose, bright, trim), group in grouped.items():
        reference = grouped[dose, bright, 0]
        check(set(group) == set(reference), "Inconsistent paired settings")
        valid = [r["measured"] for r in group.values() if r["measured"] is not None]
        matched = [
            (reference[k]["measured"]["withheld"], row["measured"]["withheld"])
            for k, row in group.items()
            if reference[k]["measured"] is not None and row["measured"] is not None
        ]
        rows = list(group.values())
        reduced = [m["withheld"] for m in valid]
        differences = [b - a for a, b in matched]
        table.append(
            dict(
                dose_mJ_cm2=dose,
                contrast="bright" if bright else "dark",
                trim_px=trim,
                settings=len(rows),
                valid=len(valid),
                positive=sum(x > 0 for x in reduced),
                paired=len(matched),
                gained=sum(a <= 0 < b for a, b in matched),
                lost=sum(a > 0 >= b for a, b in matched),
                min_reduction_pct=100 * min(reduced) if reduced else None,
                median_reduction_pct=100 * median(reduced) if reduced else None,
                max_reduction_pct=100 * max(reduced) if reduced else None,
                median_change_pp=100 * median(differences) if matched else None,
                complete_tracking=sum(x["tail"] is not None for x in valid),
                min_width_nm=min(r["width"] for r in rows),
                max_width_nm=max(r["width"] for r in rows),
                min_nominal_nm=min(r["nominalWidth"] for r in rows),
                max_nominal_nm=max(r["nominalWidth"] for r in rows),
            )
        )
    return table


def encode(table):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k: f"{v:.7f}" if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue().encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path, help="NDJSON generated by research/sem_grid.mjs")
    parser.add_argument(
        "--output", type=Path, help="Write a new summary instead of comparing the archive"
    )
    args = parser.parse_args()
    try:
        with args.grid.open(encoding="utf-8") as stream:
            table = summary(verify(stream))
        check(len(table) == 40 and all(r["settings"] == 124 for r in table), "Incomplete grid")
        result = encode(table)
        if args.output:
            with args.output.open("xb") as target:
                target.write(result)
        else:
            check(result == ARCHIVE.read_bytes(), "Archived SEM summary differs")
        print("Reconstructed 4,960 settings and 40 sensitivity summaries")
    except (
        ValueError,
        OSError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(str(exc))

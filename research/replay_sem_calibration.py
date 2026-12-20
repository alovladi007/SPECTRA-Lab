"""Check a Studio calibration comparison against the four archived Bath bitmaps."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.replay_numeric import compare, read_json
from research.replay_sem import ATLAS, measure, sources


def bounds(values):
    return {"min": float(np.min(values)), "max": float(np.max(values))}


def reference():
    images, curve, _ = sources()
    atlas = json.loads((ATLAS / "sem.json").read_bytes())
    frames = []
    samples = []
    for dose, (meta, bitmap, scale) in images.items():
        rows = []
        for percent in range(35, 66):
            _, result = measure(bitmap, percent / 100, True)
            width, pitch = result["meanWidth"], result["pitch"]
            tick_width = width * scale
            assumed = width * (400 / pitch)
            rows.append(
                dict(
                    percent=percent,
                    lines=len(result["edges"]),
                    pitchPx=pitch,
                    widthPx=width,
                    ticksNm=tick_width,
                    nominalNm=assumed,
                    changeNm=assumed - tick_width,
                )
            )
        measurements = np.array([[r["ticksNm"], r["nominalNm"]] for r in rows])
        samples.append(measurements)
        frames.append(
            dict(
                **meta,
                vertical=result["vertical"],
                reportedNm=curve[dose],
                scaleNmPerPx=scale,
                rows=rows,
                all=bounds(measurements),
                change=bounds(measurements[:, 1] - measurements[:, 0]),
            )
        )
    adjacent = []
    for i, (a, b) in enumerate(zip(samples[:-1], samples[1:], strict=True)):
        diff = a - b
        # Check each combination explicitly, allowing independent choices of
        # threshold and scale between frames in the most conservative comparison.
        independent = np.subtract.outer(a.ravel(), b.ravel())
        adjacent.append(
            {
                "from": frames[i]["dose"],
                "to": frames[i + 1]["dose"],
                "paired": bounds(diff),
                "narrower": int((diff > 0).sum()),
                "settings": int(diff.size),
                "independentMinNm": float(independent.min()),
            }
        )
    return dict(
        version=1,
        doi=atlas["doi"],
        table=atlas["table"],
        tableSha256=atlas["table_sha256"],
        roi=dict(margin=10, bottom=60),
        bright=True,
        nominalPitchNm=400,
        barNm=1000,
        frames=frames,
        adjacent=adjacent,
    )


def replay(data):
    compare("calibration", data, reference())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    try:
        replay(read_json(args.export.read_bytes()))
    except (ValueError, TypeError, OSError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    print("Verified 248 widths and three adjacent dose comparisons on the Bath images")

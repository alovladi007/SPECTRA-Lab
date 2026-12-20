"""Independent mean-profile SEM measurement and archival source importer."""

from __future__ import annotations
import argparse
import base64
import json
from pathlib import Path
import re
import struct
import urllib.request
import numpy as np
from research.alexandria import digest
from research.sources import ATLAS

URL = "https://researchdata.bath.ac.uk/363/"
MANIFEST = Path(__file__).with_name("sem_sources.json")


def read(path):
    return read_bytes(path.read_bytes())


def read_bytes(b):
    """Decode the released uncompressed 8-bit grayscale bitmap."""
    if len(b) != 308278:
        raise ValueError("Unexpected bitmap length")
    offset = struct.unpack_from("<I", b, 10)[0]
    if (
        b[:2] != b"BM"
        or struct.unpack_from("<iiHHI", b, 18) != (640, 480, 1, 8, 0)
        or offset != 1078
    ):
        raise ValueError("Unexpected bitmap")
    shades = np.frombuffer(b[54:offset], dtype=np.uint8).reshape(256, 4)
    if not np.all(shades[:, :3] == np.arange(256)[:, None]):
        raise ValueError("Unexpected palette")
    return np.frombuffer(b[offset:], dtype=np.uint8).reshape(480, 640)[::-1]


def ticks(a):
    # Read the eleven equally spaced white tick marks above the 1 µm legend.
    idx = np.flatnonzero(a[435, 432:] > 220) + 432
    centers = [int(np.mean(g)) for g in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)]
    if len(centers) != 11 or np.ptp(np.diff(centers)) > 1:
        raise ValueError("Unrecognized scale")
    return centers


def profile(a, t):
    lo, hi = np.percentile(a, [5, 95])
    threshold = lo + t * (hi - lo)
    bright = a > threshold
    i = np.flatnonzero(bright[:-1] != bright[1:])
    edges = i + (threshold - a[i]) / (a[i + 1] - a[i])
    edges = edges[int(bright[0]) :]
    edges = edges[: len(edges) // 2 * 2].reshape(-1, 2)
    if len(edges) < 3:
        raise ValueError("Insufficient complete lines")
    return dict(
        threshold=float(threshold),
        width=float(np.mean(edges[:, 1] - edges[:, 0])),
        pitch=float(np.median(np.diff(edges.mean(1)))),
        edges=edges.tolist(),
    )


def run(root):
    folder = root / "bath"
    folder.mkdir(parents=True, exist_ok=True)
    sources = json.loads(MANIFEST.read_text())
    images = []
    for i, (name, sha) in enumerate(sources.items(), 1):
        url = URL + str(i) + "/" + name
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=90) as stream:
                b = stream.read(1_000_000)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(b)
            if digest(tmp) != sha:
                raise ValueError("Download changed")
            tmp.replace(path)
        if digest(path) != sha:
            raise ValueError("Invalid source")
        if i == 5:
            curve = [
                [int(x), int(y)]
                for x, y in re.findall(r"^\s*(\d+)\s+(\d+)\s*$", path.read_text(), re.M)
            ]
            if len(curve) != 7:
                raise ValueError("Unexpected dose curve")
            continue
        pixels = read(path)
        bar = ticks(pixels)
        field = pixels[10:420, 10:630].astype(float)
        vertical = bool(np.std(field.mean(0)) > np.std(field.mean(1)))
        intensity = field.mean(0 if vertical else 1)
        checks = [profile(intensity, t) for t in (0.35, 0.5, 0.65)]
        images.append(
            dict(
                url=url,
                sha256=sha,
                dose=40 + i * 10,
                bar=bar,
                vertical=vertical,
                checks=checks,
                bmp=base64.b64encode(path.read_bytes()).decode(),
            )
        )
    data = dict(images=images, curve=curve, doi="10.15125/BATH-00363", table=url, table_sha256=sha)
    for image in images:
        factor = 1000 / (image["bar"][-1] - image["bar"][0])
        print(
            image["dose"],
            dict(curve)[image["dose"]],
            image["vertical"],
            [round(c["width"] * factor, 3) for c in image["checks"]],
            round(image["checks"][1]["pitch"] * factor, 3),
        )
    (ATLAS / "sem.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)

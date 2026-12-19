"""Stream experimental opXRD patterns and preserve wavelength, support and source IDs."""

from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path
import numpy as np
from stream_unzip import stream_unzip

from research.alexandria import signature
from research.sources import ATLAS

URL = "https://zenodo.org/records/15298026/files/opxrd.zip"
SIZE = 1400997733
MD5 = "e8e9800a8ecd2b7f01a764fdf77d5c53"


def fetch():
    """Read bounded byte ranges of the immutable archive, checking every offset."""
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    block = 16 * 1024 * 1024
    for offset in range(0, SIZE, block):
        end = min(SIZE, offset + block) - 1
        for trial in range(5):
            try:
                req = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-{end}"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    if (
                        r.status != 206
                        or r.headers.get("Content-Range") != f"bytes {offset}-{end}/{SIZE}"
                    ):
                        raise ValueError("Unexpected stream range")
                    chunk = r.read(block + 1)
                if len(chunk) != end - offset + 1:
                    raise ValueError("Short range")
                break
            except (ValueError, OSError) as e:
                if trial == 4:
                    raise
                print(type(e).__name__, str(e)[:70], flush=True)
                time.sleep(2**trial)
        md5.update(chunk)
        sha.update(chunk)
        for i in range(0, len(chunk), 65536):
            yield chunk[i : i + 65536]
        print("bytes", end + 1, flush=True)
    if (
        md5.hexdigest() != MD5
        or sha.hexdigest() != "38b62bcddf976debb3e41d2597d3f14ac6c1f1c8a33565a84a98ef38ba3b6044"
    ):
        raise ValueError("Unexpected archive checksum")
    print("sha256", sha.hexdigest(), flush=True)


def decode(x):
    return json.loads(x) if isinstance(x, str) else x


def phase_label(phase, symbols):
    atoms = decode(phase["basis"])
    comp = Counter()
    for a in atoms:
        site = decode(a)
        name = re.fullmatch(r"([A-Z][a-z]?)(?:[0-9.]*[-+])?", site["symbol"])
        if not name or name[1] not in symbols or abs(float(site["occupancy"]) - 1.0) > 1e-6:
            return None
        comp[name[1]] += 1
    return signature(comp) if comp else None


def process(doc, name, symbols):
    l = decode(doc["label"])
    if l.get("is_simulated") is not False:
        return "simulated_or_unknown"
    phases = decode(l.get("phases"))
    if not phases or len(phases) != 1:
        return "other_phase_count"
    p = decode(phases[0])
    if not p or not p.get("basis"):
        return "missing_basis"
    key = phase_label(p, symbols)
    if key is None:
        return "disorder_or_element"
    beam = decode(l.get("xray_info"))
    if not beam or not beam.get("primary_wavelength"):
        return "no_wavelength"
    wavelength = float(beam["primary_wavelength"])
    if not 1.539 <= wavelength <= 1.543:
        return "other_wavelength"
    x = np.asarray(doc["two_theta_values"], dtype=float)
    y = np.asarray(doc["intensities"], dtype=float)
    if (
        x.shape != y.shape
        or x.ndim != 1
        or len(x) < 200
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        return "malformed"
    if np.min(np.diff(x)) <= 0 or np.max(np.diff(x)) > 0.101:
        return "sampling"
    angles = np.arange(100, 1801) / 20
    lo, hi = np.searchsorted(angles, [x[0], x[-1]])
    hi = int(min(1700, hi if hi < len(angles) and angles[hi] == x[-1] else hi - 1))
    if hi - lo < 600:
        return "short_window"
    v = np.interp(angles[lo : hi + 1], x, y)
    v -= min(v.min(), 0)
    if np.ptp(v) <= 0:
        return "flat"
    values = np.rint(v / v.max() * 65535).astype(int).tolist()
    return dict(
        key=key,
        source=name,
        wavelength=wavelength,
        secondary=beam.get("secondary_wavelength"),
        start=int(lo),
        values=values,
    )


def run(root):
    root.mkdir(exist_ok=True, parents=True)
    symbols = set(json.loads((ATLAS / "ensemble.json").read_bytes())["elements"])
    summary = Counter()
    samples = set()
    seen = set()
    tmp = root / "measured.ndjson.gz.part"
    chunks = fetch()
    with gzip.open(tmp, "wt", compresslevel=2) as f:
        for raw, size, parts in stream_unzip(chunks):
            name = raw.decode("utf8", "replace")
            content = bytearray()
            for part in parts:
                if len(content) + len(part) > 32000000:
                    raise ValueError("Oversized record")
                content.extend(part)
            if not name.endswith(".json"):
                continue
            try:
                doc = json.loads(content)
                result = process(doc, name, symbols)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                result = "unsupported_" + type(exc).__name__
                if not summary[result]:
                    print(name, result, str(exc)[:60], flush=True)
            if isinstance(result, str):
                summary[result] += 1
            else:
                key = hashlib.sha256(
                    json.dumps([result["start"], result["values"]]).encode()
                ).digest()
                if key in seen:
                    summary["duplicate_pattern"] += 1
                    continue
                seen.add(key)
                samples.add(result["key"])
                summary["accepted"] += 1
                f.write(json.dumps(result, separators=(",", ":")) + "\n")
            if sum(summary.values()) % 1000 == 0:
                print(
                    "patterns", sum(summary.values()), summary["accepted"], len(samples), flush=True
                )
    # Exhaust any bytes remaining after the directory. Verify before publication.
    for _ in chunks:
        pass
    print(summary, flush=True)
    if not samples:
        raise ValueError("No usable data")
    tmp.replace(root / "measured.ndjson.gz")
    (root / "measured_counts.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)

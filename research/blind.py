"""Controlled ablation of symmetry information, trained from the immutable index."""

from __future__ import annotations
import argparse
import json
import sqlite3
import hashlib
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.alexandria import MANIFEST, digest
from research.sources import ATLAS


def restore_array(dbfile, root):
    """Publish the original input array only after checking the archived fingerprint."""
    expected = json.loads((ATLAS / "symmetry.json").read_bytes())["identity"]["input"]
    with TemporaryDirectory(dir=root) as directory:
        scratch = Path(directory)
        make(dbfile, scratch)
        if (scratch / "input.sha256").read_text().strip() != expected:
            raise ValueError("Reconstructed training array differs from the release")
        (scratch / "training.npy").replace(root / "training.npy")


def make(dbfile, root):
    """Restore original rows in shard order, with reduced integer counts."""
    import re

    # Read the literal symbols without loading the training runtime.
    # The public file has zero in the first position for padding.
    elements = json.loads((ATLAS / "ensemble.json").read_text())["elements"]
    ids = {k: i for i, k in enumerate(elements)}
    n = json.loads((ATLAS / "population.json").read_text())["rows"]
    root.mkdir(exist_ok=True, parents=True)
    p = root / "training.npy"
    tmp = root / "constructing.npy"
    data = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int16, shape=(n, 28))
    pat = re.compile(r"([A-Z][a-z]?)(\d+)")
    with closing(
        sqlite3.connect(dbfile.resolve().as_uri() + "?immutable=1&mode=ro", uri=True)
    ) as con:
        files = json.loads(MANIFEST.read_text())
        if con.execute("SELECT sha256,rows FROM source ORDER BY shard").fetchall() != [
            (f["sha256"], f["rows"]) for f in files
        ]:
            raise ValueError("Wrong index")
        order = iter((j, k) for j, f in enumerate(files) for k in range(f["rows"]))
        for i, (c, system, sg, gap, hull, j, k) in enumerate(
            con.execute(
                "SELECT composition,system,sg,gap,hull,shard,ordinal FROM material ORDER BY rowid"
            )
        ):
            if (j, k) != next(order):
                raise ValueError("Unexpected row order")
            parts = pat.findall(c)
            if not 0 < len(parts) <= 12 or "".join(a + b for a, b in parts) != c:
                raise ValueError(c)
            for col, (key, count) in enumerate(parts):
                data[i, col] = ids[key]
                data[i, col + 12] = int(count)
            group = int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10
            data[i, -4:] = [sg, group, gap >= 0.5, hull <= 0.05]
            if i % 500000 == 0:
                print("Reconstructed", i, flush=True)
        if i + 1 != n:
            raise ValueError("Incomplete input")
    data.flush()
    del data
    tmp.replace(p)
    (root / "input.sha256").write_text(digest(p) + "\n")


def fit(root):
    from research.composition import train
    from research.export_models import support

    expected = json.loads((ATLAS / "ensemble.json").read_text())
    for key, values in support(np.load(root / "training.npy", mmap_mode="r")).items():
        if expected[key] != values:
            raise ValueError("Changed training support for " + key)

    if digest(root / "training.npy") != (root / "input.sha256").read_text().strip():
        raise ValueError("Aborted after input change")
    spec = json.loads((ATLAS / "crystal.json").read_text())
    train(root, spec["seeds"], spec["epochs"], blind=True, output=root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--fit", action="store_true")
    a = parser.parse_args()
    if a.index:
        make(a.index, a.root)
    if a.fit:
        fit(a.root)

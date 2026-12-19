"""Out-of-core supervised extraction and unit checks for the pinned Alexandria release.

Build one bounded example per structure. Each prompt supplies the scientific
evidence. Learning to read a supplied record is separate from predicting an
unknown gap. The reference program is authoritative at evaluation time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import sqlite3
import struct
import tempfile
from collections import Counter
from contextlib import closing
from functools import lru_cache
from pathlib import Path

RELEASE = "Alexandria PBE 2025.07.02"
DATABASE_SHA256 = "9f5162b5b425baccf3685c5f4b9fe907509a5bd7df60ab3d89cccf289bc55f2c"
SPLITS = ("test", "validation", "train")
TASKS = ("joint_screen", "gap_order", "hull_limit")
FORMAT = 1
RID = struct.Struct("<I")
SELECT = "SELECT id,formula,system,sg,gap,direct,hull,shard,ordinal,formation FROM material WHERE rowid=?"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=16384)
def split(system):
    if not isinstance(system, str) or not system:
        raise ValueError("Missing chemical system")
    bucket = int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10
    return SPLITS[min(2, bucket)]


def db(path):
    c = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    c.execute("PRAGMA query_only=ON")
    return c


def task_for(shard, ordinal):
    # Reproducible assignment with no dependence on the measured values.
    value = hashlib.blake2b(RID.pack(shard) + RID.pack(ordinal), digest_size=4).digest()
    return TASKS[int.from_bytes(value, "little") % len(TASKS)]


def example(row):
    mid, formula, system, sg, gap, direct, hull, shard, ordinal = row[:9]
    if any(v is not None and not math.isfinite(v) for v in [gap, direct, hull]):
        raise ValueError("Nonfinite evidence")
    task = task_for(shard, ordinal)
    # Present enough significant digits to reproduce boundary decisions.
    data = dict(
        id=mid, formula=formula, space_group=sg, gap_eV=gap, direct_eV=direct, hull_eV_per_atom=hull
    )
    if task == "joint_screen":
        question = "Do the calculated values satisfy both gap >= 0.5 eV and energy above hull <= 0.05 eV/atom?"
        missing = gap is None or hull is None
        ok = not missing and gap >= 0.5 and hull <= 0.05
    elif task == "gap_order":
        question = (
            "Is the reported direct gap at least the fundamental gap, using the reported digits?"
        )
        missing = gap is None or direct is None
        ok = not missing and direct >= gap
    else:
        limit = (10, 25, 50, 100)[(ordinal + shard) % 4]
        question = (
            f"Is the reported energy above hull at most {limit} meV/atom? The source uses eV/atom."
        )
        missing = hull is None
        ok = not missing and hull <= limit / 1000
    label = "unknown" if missing else ("yes" if ok else "no")
    directive = 'Return only JSON with keys "id" and "decision". Copy the source id. Use "yes" or "no", or "unknown" if a required value is null.'
    prompt = f"{RELEASE} calculation. {question} {directive}\n{json.dumps(data,allow_nan=False,separators=(',',':'))}"
    return dict(
        prompt=prompt,
        response=json.dumps(dict(id=mid, decision=label), separators=(",", ":")),
        task=task,
        source=dict(release=RELEASE, id=mid, shard=shard, ordinal=ordinal),
        split=split(system),
    )


def grade(item, answer):
    """No fuzzy parsing, extra fields, duplicate keys or generated source IDs."""
    if not isinstance(answer, str) or len(answer) > 1024:
        return "invalid"
    try:
        pairs = json.loads(
            answer,
            object_pairs_hook=lambda values: (
                dict(values) if len(values) == len(dict(values)) else None
            ),
        )
    except (ValueError, RecursionError):
        return "invalid"
    if (
        not isinstance(pairs, dict)
        or set(pairs) != {"id", "decision"}
        or not isinstance(pairs["id"], str)
        or pairs["decision"] not in ("yes", "no", "unknown")
    ):
        return "invalid"
    ref = json.loads(item["response"])
    if pairs["id"] != ref["id"]:
        return "wrong_source"
    return "correct" if pairs["decision"] == ref["decision"] else "wrong_decision"


def prepare(database, target, *, expected=DATABASE_SHA256):
    if target.exists():
        raise FileExistsError("Choose a fresh split directory")
    if sha(database) != expected:
        raise ValueError("Wrong database release")
    target.parent.mkdir(parents=True, exist_ok=True)
    counts = {s: Counter() for s in SPLITS}
    sample = {}
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        folder = Path(folder)
        paths = {s: folder / (s + ".u32") for s in SPLITS}
        outputs = {s: p.open("wb", buffering=1 << 18) for s, p in paths.items()}
        try:
            with closing(db(database)) as c:
                for i, system, shard, ordinal in c.execute(
                    "SELECT rowid,system,shard,ordinal FROM material ORDER BY rowid"
                ):
                    category = split(system)
                    task = task_for(shard, ordinal)
                    if counts[category][task] == 0:
                        sample[category, task] = example(c.execute(SELECT, (i,)).fetchone())
                    outputs[category].write(RID.pack(i))
                    counts[category][task] += 1
        finally:
            for stream in outputs.values():
                stream.close()
        receipt = dict(
            format=FORMAT,
            release=RELEASE,
            database_sha256=expected,
            partitions={
                key: dict(n=sum(counts[key].values()), tasks=dict(counts[key]), sha256=sha(path))
                for key, path in paths.items()
            },
            examples=[sample[k] for k in sorted(sample)],
        )
        if any(p["n"] == 0 for p in receipt["partitions"].values()):
            raise ValueError("Empty partition")
        (folder / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
        folder.rename(target)
    return receipt


class AtlasPairs:
    """Read-only split reader. Each process reopens its own index and DB connection."""

    version = FORMAT

    def __init__(
        self, database, index, category, *, limit=None, expected=DATABASE_SHA256, verified=False
    ):
        self.database = Path(database)
        self.index = Path(index)
        self.category = category
        if category not in SPLITS:
            raise ValueError("Unknown split")
        manifest = json.loads((self.index / "manifest.json").read_bytes())
        if (
            manifest["format"] != self.version
            or manifest["database_sha256"] != expected
            or (not verified and sha(self.database) != expected)
        ):
            raise ValueError("Unexpected database or manifest")
        self.file = self.index / (category + ".u32")
        partition = manifest["partitions"][category]
        if (
            self.file.stat().st_size != RID.size * partition["n"]
            or sha(self.file) != partition["sha256"]
        ):
            raise ValueError("Corrupt index")
        self.n = partition["n"]
        self.limit = self.n if limit is None else int(limit)
        if not 0 < self.limit <= self.n:
            raise ValueError("Invalid sample limit")
        self.handles = None

    def __getstate__(self):
        return dict(self.__dict__, handles=None)

    def close(self):
        if self.handles:
            _, conn, offsets = self.handles
            offsets.close()
            conn.close()
            self.handles = None

    def __len__(self):
        return self.limit

    def __getitem__(self, index):
        return example(self.read_row(index))

    def read_row(self, index):
        if index < 0 or index >= self.limit:
            raise IndexError(index)
        if self.handles is None or self.handles[0] != os.getpid():
            self.close()
            with self.file.open("rb") as f:
                offsets = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.handles = os.getpid(), db(self.database), offsets
        _, conn, offsets = self.handles
        # Deterministic coverage across the full release when a limit is set.
        position = int(index) * self.n // self.limit
        rid = RID.unpack_from(offsets, RID.size * position)[0]
        row = conn.execute(SELECT, (rid,)).fetchone()
        if not row or split(row[2]) != self.category:
            raise ValueError("Missing row or split leakage")
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    result = prepare(args.database, args.index)
    print(result["partitions"])

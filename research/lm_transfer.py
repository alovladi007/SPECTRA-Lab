"""Frozen Qwen and character baseline evaluation outside the adapter development shard."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from research.alexandria import digest
from research.screening_data import fold, prompt, split_and_digest
from research.weights import verify

HOME = Path(__file__).resolve().parent
MODEL = HOME / "models/0.5B"
HEADER = [
    "id",
    "system",
    "shard",
    "ordinal",
    "formula",
    "sg",
    "target",
    "partition",
    "base",
    "lora",
    "ngram",
]
SIZES = {"calibration": 2048, "test": 8192}
BATCH = 16


def cohort(dbfile):
    release = json.loads((HOME / "release.json").read_bytes())
    if digest(dbfile) != release["database_sha256"]:
        raise ValueError("Expected frozen Alexandria database")
    meta = json.loads((MODEL / "metrics.json").read_bytes())
    for name, key in [
        ("adapter_model.safetensors", "adapter_sha256"),
        ("adapter_config.json", "config_sha256"),
    ]:
        path = MODEL / name
        if (
            digest(path) != meta[key]
            or digest(path) != release["artifacts"][str(path.relative_to(HOME.parent))]
        ):
            raise ValueError("Adapter changed")
    (train, _, _), sha = split_and_digest(dbfile.parent, meta["train_rows"], 2048)
    if sha != meta["data_sha256"]:
        raise ValueError("Development shard projection changed")
    selected = defaultdict(list)
    # Only new chemical systems beyond the development shard. Rank once per
    # system to avoid over-counting enumerated stoichiometries and polymorphs.
    with closing(
        sqlite3.connect(dbfile.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        excluded = {
            row[0] for row in db.execute("SELECT DISTINCT system FROM material WHERE shard=0")
        }

        def rank(text):
            return hashlib.sha256(("spectra-transfer-v1|" + text).encode()).digest()

        candidates = {}
        for mid, system, shard, pos, formula, sg, gap in db.execute(
            "SELECT id,system,shard,ordinal,formula,sg,gap FROM material NOT INDEXED "
            "WHERE shard>0 AND gap IS NOT NULL"
        ):
            if system in excluded:
                continue
            group = fold(system)
            if group > 1:
                excluded.add(system)
                continue
            order = rank(mid)
            if system not in candidates or candidates[system][0] > order:
                candidates[system] = (
                    order,
                    (
                        mid,
                        system,
                        shard,
                        pos,
                        formula,
                        sg,
                        int(gap >= 0.5),
                        "test" if group == 0 else "calibration",
                    ),
                )
        for system, (_, row) in candidates.items():
            selected[row[-1]].append((rank(system), row))
    rows = []
    for part, size in SIZES.items():
        if len(selected[part]) < size:
            raise ValueError("Insufficient independent systems")
        rows += [r for _, r in sorted(selected[part])[:size]]
    return train, rows


def checkpoint(stream, rows):
    """Validate the existing prefix and prepare its append-only CSV writer."""
    stream.seek(0)
    writer = csv.writer(stream, lineterminator="\n")
    done = 0
    for line_number, line in enumerate(stream, start=1):
        # A truncated number can still parse as a finite float. Appending directly
        # after it would also concatenate the next system ID with that number.
        if not line.endswith("\n"):
            raise ValueError("Unterminated checkpoint row. Restore the last complete batch first.")
        try:
            item = next(csv.reader([line], strict=True))
        except csv.Error as exc:
            raise ValueError(f"Invalid checkpoint CSV on line {line_number}") from exc
        if line_number == 1:
            if item != HEADER:
                raise ValueError("Bad checkpoint header")
            continue
        if (
            done >= len(rows)
            or len(item) != len(HEADER)
            or item[:8] != list(map(str, rows[done]))
            or not np.isfinite(list(map(float, item[8:]))).all()
        ):
            raise ValueError(f"Resume file differs from frozen sample on line {line_number}")
        done += 1
    if done % BATCH:
        raise ValueError("Interrupted batch. Restore the last complete batch first.")
    if stream.tell() == 0:
        writer.writerow(HEADER)
    return done, writer


def score(root, path, threads):
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from research.gap_lm import Probe

    torch.set_num_threads(threads)
    base = root / "base-small"
    verify(base, "0.5B")
    train, rows = cohort(root / "pbe/alexandria.sqlite")
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), lowercase=False)
    control = LogisticRegression(max_iter=500).fit(
        vectorizer.fit_transform([r[1] for r in train]), [r[2] for r in train]
    )
    model = Probe(base, MODEL)
    print("Verified model, adapter, training cohort and held-out split", flush=True)
    start = time.monotonic()
    with path.open("a+", encoding="utf8", newline="") as stream:
        done, writer = checkpoint(stream, rows)
        for offset in range(done, len(rows), BATCH):
            batch = rows[offset : offset + BATCH]
            text = [prompt(r[4], r[5]) for r in batch]
            linear = control.decision_function(vectorizer.transform(text))
            with model.model.disable_adapter():
                raw = model.scores(text)
            tuned = model.scores(text)
            if not np.isfinite([raw, tuned, linear]).all():
                raise ValueError("Non-finite score")
            writer.writerows(
                [*r, a, b, c] for r, a, b, c in zip(batch, raw, tuned, linear, strict=True)
            )
            stream.flush()
            if (offset - done) % 128 == 0:
                print(
                    f"{offset + len(batch)}/{len(rows)} · {time.monotonic() - start:.1f} s",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    score(args.root, args.out, args.threads)

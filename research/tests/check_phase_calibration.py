"""Audit all test errors and intervals using exported calculation CSVs, one window at a time."""

import csv
import json
import math
import sqlite3
from contextlib import closing
import tempfile
from pathlib import Path

import numpy as np

from research.phase_transfer_rows import audit
from research.replay_numeric import check
from research.replay_phase_transfer import UNITS, reference
from research.sources import ATLAS
from research.tests.test_phase_transfer_rows import verify_csv


def close(actual, expected):
    check(np.allclose(actual, expected, rtol=0, atol=1e-11), f"{actual} differs from {expected}")


def verify_modes(path, counts):
    """Regroup the exported evidence in SQLite without the study screen or family code."""
    with (
        closing(sqlite3.connect(":memory:")) as db,
        path.open(encoding="utf-8", newline="") as stream,
    ):
        db.execute("CREATE TABLE evidence(k TEXT,g REAL,d REAL,h REAL,e REAL)")
        db.executemany(
            "INSERT INTO evidence VALUES(?,?,?,?,?)",
            (
                (
                    r["composition"],
                    r["gap_eV"],
                    r["direct_eV"],
                    r["hull_eV_atom"],
                    r["relative_meV_atom"],
                )
                for r in csv.DictReader(stream)
            ),
        )
        row = db.execute("""
            WITH families AS (
                SELECT k, MAX(g < 0.5 OR g > 3 OR d < g OR d-g > 0.0500000001) AS electronic,
                       MAX(h < 0 OR h > 0.05) AS hull, SUM(e > 50.000000001) AS beyond,
                       SUM(e > 50.000000001 AND (h < 0 OR h > 0.05)) AS excluded
                FROM evidence GROUP BY k
            )
            SELECT SUM(NOT electronic AND NOT hull), SUM(electronic AND NOT hull),
                   SUM(hull AND NOT electronic), SUM(hull AND electronic),
                   SUM(beyond), SUM(excluded) FROM families
            """).fetchone()
        fields = ("passAll", "electronicOnly", "hullOnly", "both", "rowsBeyond50", "beyondFailHull")
        check(row == tuple(counts[k] for k in fields), "Failure modes differ")


def verify(path, cell):
    with path.open(encoding="utf-8", newline="") as stream:
        anchors = [r for r in csv.DictReader(stream) if r["anchor"] == "1"]
    y = [int(r["conflict"]) for r in anchors]
    shifted = []
    for name, field in (
        ("model", "model_probability"),
        ("spaceGroup", "space_group_probability"),
        ("constant", "training_probability"),
    ):
        metric = cell["adjusted"][name]
        factor = math.exp(metric["offset"])
        p = [float(r[field]) for r in anchors]
        q = [v * factor / (1 - v + v * factor) for v in p]
        shifted.append(q)
        check(len(y) == metric["n"] and sum(y) == metric["positive"], "Outcomes")
        close(math.fsum(q) / len(y), metric["mean"])
        close(math.fsum((a - b) ** 2 for a, b in zip(q, y, strict=True)) / len(y), metric["brier"])
        close(
            -math.fsum(math.log(a if b else 1 - a) for a, b in zip(q, y, strict=True)) / len(y),
            metric["logLoss"],
        )
    by_system = {}
    for row, target, anchor, prior in zip(anchors, y, *shifted[:2], strict=True):
        group = by_system.setdefault(row["element_set"], np.zeros(3))
        loss = (anchor - target) ** 2
        group += [
            1,
            (float(row["model_probability"]) - target) ** 2 - loss,
            (prior - target) ** 2 - loss,
        ]
    blocks = np.stack([by_system[k] for k in sorted(by_system)])
    rng = np.random.default_rng(5713)
    draws = []
    for _ in range(40):
        # Count multiplicities instead of indexing the per-composition error vectors.
        idx = rng.integers(len(blocks), size=(50, len(blocks)))
        counts = np.stack([np.bincount(v, minlength=len(blocks)) for v in idx])
        samples = counts @ blocks
        draws.append(samples[:, 1:] / samples[:, 0:1])
    limits = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    for i, field in enumerate(("versusFrozen", "versusSpaceGroup")):
        close([sum(blocks[:, i + 1]) / len(y), *limits[:, i]], cell[field])


def run(database):
    source = reference()
    study = json.loads((ATLAS / "phase_calibration.json").read_bytes())
    check(
        [c["window"] for c in study["cells"]] == [c["window"] for c in source["cells"]], "Windows"
    )
    with tempfile.TemporaryDirectory() as work:
        for c in study["cells"]:
            selection = dict(window=c["window"], cohort="all", method=0)
            packet = dict(
                schema="spectra.phase-transfer.v1", study=source, units=UNITS, selection=selection
            )
            path = Path(work) / "evidence.csv"
            result = audit(database, packet, path)
            verify_csv(path, packet, result["csv"])
            modes = next(
                g
                for g in result["failureModes"]
                if g["window"] == c["window"] and g["cohort"] == "all"
            )
            verify_modes(path, modes)
            verify(path, c)
            print(
                c["window"],
                result["csv"]["rows"],
                "calculation rows, errors and intervals verified",
                flush=True,
            )
            path.unlink()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    run(parser.parse_args().database)

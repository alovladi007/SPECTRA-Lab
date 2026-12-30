"""Reconstruct the held-out chemical systems and measure cohort shift on Alexandria PBE."""

import hashlib
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import groupby
from operator import itemgetter

import numpy as np

from research.alexandria import digest
from research.discovery import Record, deserialize, encode, predict
from research.phase_risk import DATABASE
from research.replay_numeric import check

QUERY = """
SELECT composition, system, id, formation, shard, ordinal,
 CASE WHEN gap IS NULL OR direct IS NULL OR hull IS NULL THEN NULL
      ELSE gap BETWEEN 0.5 AND 3.0 AND hull BETWEEN 0 AND 0.05
        AND direct BETWEEN gap AND gap+0.0500000001 END
FROM material NOT INDEXED ORDER BY composition
"""


def cases(db, elements, counts):
    """Screen all test systems. Do not condition on a successful anchor calculation."""
    for key, group in groupby(db.execute(QUERY), itemgetter(0)):
        rows = list(group)
        counts["compositions"] += 1
        counts["calculations"] += len(rows)
        system = rows[0][1]
        if int.from_bytes(hashlib.sha256(system.encode()).digest()[:4], "big") % 10 != 0:
            continue
        counts["heldOut"] += 1
        if any(r[3] is None for r in rows):
            counts["missingFormation"] += 1
            continue
        first = min(rows, key=lambda r: (r[3], r[2]))
        window = [r for r in rows if (r[3] - first[3]) * 1000 <= 50 + 1e-9]
        if any(r[6] is None for r in window):
            counts["unknownScreen"] += 1
            continue
        atoms = system.split("-")
        if len(atoms) > 7 or not set(atoms) <= elements:
            counts["unsupported"] += 1
            continue
        if any(r[6] for r in window):
            cohort = "selected" if len(window) > 1 else "single"
        else:
            cohort = "noPass"
        yield cohort, Record(key, system, 0, first[2], first[3], first[4], first[5], len(window))


def stress(database, atlas):
    if digest(database) != DATABASE:
        raise ValueError("Expected the pinned, unmodified PBE index")
    elements = atlas["elements"]
    models = deserialize(atlas["networks"], len(elements))
    ridge = atlas["ridge"]
    bounds = np.asarray(atlas["support"])
    broad = atlas.get("general")
    if broad:
        broad_params = {k: np.asarray(v) for k, v in broad["network"]["parameters"].items()}
        broad_errors = {}
    counts = Counter(
        calculations=0,
        compositions=0,
        heldOut=0,
        missingFormation=0,
        unknownScreen=0,
        unsupported=0,
    )
    names = ("selected", "single", "noPass")
    hashes = {k: hashlib.sha256() for k in names}
    stats = {k: [] for k in names}
    held = {r[0]: r for r in atlas["test"]}

    def run_batch(batch):
        records = [r for _, r in batch]
        ids, f, x, y = encode(records, elements)
        graph = predict(models, ids, f, atlas["center"]).mean(axis=1)
        linear = x @ ridge["weights"] + ridge["intercept"]
        if broad:
            general = predict([broad_params], ids, f, broad["center"])[:, 0]
        outside = np.any((x > 0) & ((x < bounds[:, 1]) | (x > bounds[:, 2])), axis=1)
        for i, (k, r) in enumerate(batch):
            hashes[k].update(f"{r.key} {r.identifier}\n".encode())
            if k == "selected":
                item = held.pop(r.key)
                check(
                    item[1:6] == [r.identifier, r.formation, r.shard, r.ordinal, r.size]
                    and abs(item[6] - graph[i]) < 1e-10,
                    f"Screen or prediction mismatch for {r.key}",
                )
            extra = 0
            if broad:
                extra = general[i] - y[i]
                broad_errors[r.system] = max(broad_errors.get(r.system, 0), abs(extra))
            stats[k].append((graph[i] - y[i], linear[i] - y[i], outside[i], extra))

    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.execute("PRAGMA temp_store=FILE")
        batch = []
        for pair in cases(db, set(elements), counts):
            batch.append(pair)
            if len(batch) == 4096:
                run_batch(batch)
                batch.clear()
        if batch:
            run_batch(batch)
    check(not held, "Missing selected test compositions")
    result = {}
    for name in names:
        graph, linear, outside, extra = np.asarray(stats[name]).T
        result[name] = dict(
            n=len(graph),
            outside=int(sum(outside)),
            rosterSHA256=hashes[name].hexdigest(),
            mae=float(np.mean(abs(graph))),
            rmse=float(np.sqrt(np.mean(graph**2))),
            ridgeMAE=float(np.mean(abs(linear))),
            inside=[int((abs(graph) <= level["radius"]).sum()) for level in atlas["calibration"]],
        )
        if broad:
            result[name]["generalMAE"] = float(np.mean(abs(extra)))
            result[name]["generalInside90"] = int((abs(extra) <= broad["radius90"]).sum())
    summary = {"database": DATABASE, "counts": dict(counts), "cohorts": result}
    if broad:
        summary["systems"] = len(broad_errors)
        summary["generalSystems90"] = int(
            sum(v <= broad["radius90"] for v in broad_errors.values())
        )
    return summary

"""Train a broader-domain control without conditioning on a successful gap or hull screen."""

import hashlib
import math
import sqlite3
from contextlib import closing

import numpy as np

from research.alexandria import digest
from research.discovery import Record, encode, fingerprint, fit, group_errors, partitions, predict
from research.phase_risk import DATABASE
from research.replay_numeric import check

SEED = 3517
EPOCHS = 80
QUERY = """
SELECT composition, system, MIN(formation), COUNT(*)
FROM material NOT INDEXED
GROUP BY composition,system
HAVING COUNT(formation)=COUNT(*)
ORDER BY composition
"""


def sample(database, elements):
    """Use a reproducible 1/32 sample of non-test systems for a complementary fit."""
    if digest(database) != DATABASE:
        raise ValueError("Unexpected database")
    rows = []
    allowed = set(elements)
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA temp_store=FILE")
        for key, system, formation, n in db.execute(QUERY):
            raw = hashlib.sha256(system.encode()).digest()
            fold = int.from_bytes(raw[:4], "big") % 10
            if fold == 0 or int.from_bytes(raw[4:8], "big") % 32:
                continue
            species = system.split("-")
            if len(species) <= 7 and set(species) <= allowed:
                rows.append(Record(key, system, fold, "", formation, 0, 0, n))
    return rows


def evaluate(rows, elements, network=None):
    ix = partitions(rows)
    check(not ix["test"].size, "Test examples crossed into the complementary fit")
    train, val, cal = (ix[k] for k in ("train", "validation", "calibration"))
    ids, f, x, y = encode(rows, elements)
    center = float(y[train].mean())
    if network is None:
        network = fit(SEED, len(elements), ids, f, y, train, val, center, epochs=EPOCHS)
    check(network["seed"] == SEED and 1 <= network["epoch"] <= EPOCHS, "Unexpected checkpoint")
    params = {k: np.asarray(v) for k, v in network["parameters"].items()}
    pred = predict([params], ids, f, center)[:, 0]
    check(
        abs(network["validationMAE"] - np.mean(abs(pred[val] - y[val]))) < 1e-10,
        "Validation error changed",
    )
    maxima = np.sort(group_errors(pred[cal] - y[cal], [rows[i].system for i in cal]))
    support = []
    for i in range(len(elements)):
        values = x[train, i]
        seen = values[values > 0]
        support.append([len(seen), float(seen.min()), float(seen.max())])
    return {
        "network": network,
        "modelSHA256": fingerprint([network]),
        "center": center,
        "support": support,
        "splits": {
            name: {
                "compositions": len(split),
                "systems": len({rows[i].system for i in split}),
                "calculations": sum(rows[i].size for i in split),
                "rosterSHA256": hashlib.sha256(
                    "\n".join(rows[i].key for i in split).encode()
                ).hexdigest(),
            }
            for name, split in ix.items()
            if name != "test"
        },
        "radius90": float(maxima[math.ceil(0.90 * (len(maxima) + 1)) - 1]),
    }

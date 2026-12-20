"""Recover the evidence behind every transfer cell directly from the pinned PBE index.

Reconstruct the training controls without CSV expansions or NumPy. Avoid using
the original trainer, its eligibility function or its weighting routines.
"""

import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile

from research.alexandria import digest
from research.phase_bounds import load as archived_test
from research.replay_numeric import check
from research.replay_phase_transfer import reference, replay
from research.replay_phase_triage import calculate
from research.sources import ATLAS

# Keep the entire family (including rows with missing energies) until eligibility
# is decided. A passing anchor must be in the preliminary candidate set.
QUERY = """
WITH candidate AS MATERIALIZED (
 SELECT DISTINCT composition FROM material NOT INDEXED
 WHERE gap BETWEEN 0.5 AND 3.0 AND hull BETWEEN 0 AND 0.05
   AND direct BETWEEN gap AND gap+0.0500000001
)
SELECT composition,system,id,sg,formation,gap,direct,hull,shard,ordinal,
 CASE WHEN gap IS NULL OR direct IS NULL OR hull IS NULL THEN NULL
      ELSE gap BETWEEN 0.5 AND 3.0 AND hull BETWEEN 0 AND 0.05
        AND direct BETWEEN gap AND gap+0.0500000001 END AS hit
FROM material NOT INDEXED
WHERE composition IN (SELECT composition FROM candidate)
ORDER BY composition,formation,id
"""
HEADER = (
    "composition",
    "element_set",
    "window_meV_atom",
    "cohort",
    "weight_method",
    "id",
    "anchor",
    "sg",
    "formation_eV_atom",
    "relative_meV_atom",
    "gap_eV",
    "direct_eV",
    "hull_eV_atom",
    "shard",
    "ordinal",
    "pass",
    "normalized_weight",
    "failure_contribution",
    "conflict",
    "model_probability",
    "space_group_probability",
    "training_probability",
    "brier_gain",
    "database_sha256",
    "model_sha256",
    "source_credit",
)


def partition(system):
    return int.from_bytes(hashlib.sha256(system.encode()).digest()[:4], "big") % 10


def eligible(rows, window):
    if len(rows) < 2 or not rows[0]["hit"] or any(r["formation"] is None for r in rows):
        return []
    base = rows[0]["formation"]
    if rows[1]["formation"] == base:
        return []
    included = [r for r in rows if (r["formation"] - base) * 1000 <= window + 1e-9]
    return included if len(included) >= 2 and all(r["hit"] is not None for r in included) else []


def reconstruct(db, windows, model):
    db.row_factory = sqlite3.Row
    split = defaultdict(Counter)
    systems = defaultdict(set)
    training = defaultdict(Counter)
    test = {w: {} for w in windows}
    count = 0
    for key, source in groupby(db.execute(QUERY), itemgetter("composition")):
        rows = list(source)
        if len(rows) < 2 or rows[0]["formation"] is None or not rows[0]["hit"]:
            continue
        system = rows[0]["system"]
        fold = partition(system)
        for window in windows:
            included = eligible(rows, window)
            if not included:
                continue
            count += 1
            bad = int(any(not r["hit"] for r in included))
            if window == 50:
                name = "test" if fold == 0 else "validation" if fold == 1 else "train"
                split[name]["n"] += 1
                split[name]["positive"] += bad
                systems[name].add(system)
                if name == "train":
                    training[rows[0]["sg"]][bad] += 1
            if fold == 0:
                test[window][key] = included
    for name in split:
        split[name]["systems"] = len(systems[name])
    check(dict(split) == model["splits"], "Training or holdout split changed")
    p = split["train"]["positive"] / split["train"]["n"]
    sg = {i: (training[i][1] + 20 * p) / (training[i].total() + 20) for i in range(1, 231)}
    return test, p, sg, count


def weights(rows, method):
    if method == 0:
        return [1 / len(rows)] * len(rows)
    if method == 1:
        counts = Counter(r["sg"] for r in rows)
        return [1 / (len(counts) * counts[r["sg"]]) for r in rows]
    scale = (10, 25, 50)[method - 2]
    raw = [math.exp((rows[0]["formation"] - r["formation"]) * 1000 / scale) for r in rows]
    total = math.fsum(raw)
    return [v / total for v in raw]


def score(rows, model, p, sg):
    anchor = rows[0]
    v = dict(
        key=anchor["composition"],
        sg=anchor["sg"],
        anchor=[anchor[k] for k in ("formation", "gap", "direct", "hull")],
    )
    pred = calculate(v, model)["score"]
    prior = sg[anchor["sg"]]
    bad = int(any(not r["hit"] for r in rows))
    gain = (prior - bad) ** 2 - (pred - bad) ** 2
    return bad, pred, prior, p, gain


def close(x, y, field):
    check(math.isclose(x, y, abs_tol=1e-11, rel_tol=0), f"Reconstructed {field} differs")


def failure_modes(keys, families):
    """Count families, allowing the two failure modes on different calculations."""
    counts = dict(passAll=0, electronicOnly=0, hullOnly=0, both=0)
    beyond = outside = 0
    for key in keys:
        rows = families[key]
        electronic = hull = False
        for r in rows:
            bad_gap = not (0.5 <= r["gap"] <= 3 and 0 <= r["direct"] - r["gap"] <= 0.0500000001)
            bad_hull = not 0 <= r["hull"] <= 0.05
            check(bool(r["hit"]) == (not bad_gap and not bad_hull), "Screen decomposition")
            electronic |= bad_gap
            hull |= bad_hull
            if (r["formation"] - rows[0]["formation"]) * 1000 > 50 + 1e-9:
                beyond += 1
                outside += int(bad_hull)
        name = ("passAll", "electronicOnly", "hullOnly", "both")[int(electronic) + 2 * int(hull)]
        counts[name] += 1
    return dict(**counts, rowsBeyond50=beyond, beyondFailHull=outside)


def verify_group(group, keys, families, scores):
    check(
        group["roster"] == hashlib.sha256("\n".join(keys).encode()).hexdigest(), "Roster mismatch"
    )
    check(group["systems"] == len({families[k][0]["system"] for k in keys}), "Element-set count")
    values = [scores[k] for k in keys]
    n = len(keys)
    for index, method in enumerate(("model", "spaceGroup", "constant"), 1):
        metric = group[method]
        check(
            metric["n"] == n and metric["positive"] == sum(v[0] for v in values), "Conflict count"
        )
        close(math.fsum(v[index] for v in values) / n, metric["mean"], method + " mean")
        close(
            math.fsum((v[index] - v[0]) ** 2 for v in values) / n,
            metric["brier"],
            method + " Brier",
        )
        loss = math.fsum(-math.log(v[index] if v[0] else 1 - v[index]) for v in values) / n
        close(loss, metric["logLoss"], method + " log loss")
    close(math.fsum(v[4] for v in values) / n, group["gain"][0], "gain")
    for method, expected in enumerate(group["mixtures"]):
        fractions = []
        for key in keys:
            rows = families[key]
            w = weights(rows, method)
            close(math.fsum(w), 1, "weight sum")
            fractions.append(math.fsum(v for v, r in zip(w, rows, strict=True) if not r["hit"]))
        close(math.fsum(fractions) / n, expected[0], "failure weight")


def verify_anchors(families, scores, model):
    archived = archived_test()
    check(archived.keys() == families.keys(), "Missing test family")
    for r in model["ranking"]:
        key = r["key"]
        rows = families[key]
        check(
            [[v["id"], v["formation"], v["hit"]] for v in rows] == archived[key],
            "Alternative archive differs at " + key,
        )
        check(r["observed"] == scores[key][0], "Conflict label")
        close(r["score"], scores[key][1], "anchor prediction")
        close(r["prior"], scores[key][2], "space-group prediction")


def evidence(keys, families, scores, settings, study):
    method = settings["method"]
    for key in keys:
        rows = families[key]
        for i, (r, w) in enumerate(zip(rows, weights(rows, method), strict=True)):
            yield (
                key,
                r["system"],
                settings["window"],
                settings["cohort"],
                study["methods"][method],
                r["id"],
                int(i == 0),
                r["sg"],
                r["formation"],
                (r["formation"] - rows[0]["formation"]) * 1000,
                r["gap"],
                r["direct"],
                r["hull"],
                r["shard"],
                r["ordinal"],
                r["hit"],
                w,
                w * (1 - r["hit"]),
                *scores[key],
                study["database"],
                study["modelHash"],
                study["credit"],
            )


def publish(path, records):
    tmp = None
    try:
        with NamedTemporaryFile(
            "w", dir=path.parent, delete=False, newline="", encoding="utf-8"
        ) as f:
            tmp = Path(f.name)
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            count = 0
            for row in records:
                writer.writerow(row)
                count += 1
        sha = digest(tmp)
        path.hardlink_to(tmp)
        return dict(rows=count, sha256=sha)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def audit(path, packet=None, output=None):
    # Validate user-supplied settings before any database read or publication.
    settings = replay(packet) if packet is not None else None
    if output is not None:
        check(settings is not None and not output.exists(), "Select a cohort and a new output path")
    study = reference()
    check(digest(path) == study["database"], "Unexpected PBE database")
    source = ATLAS / "phase_triage.json"
    check(digest(source) == study["modelHash"], "Unexpected fit")
    model = json.loads(source.read_bytes())
    windows = [c["window"] for c in study["cells"]]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        test, p, sg, count = reconstruct(db, windows, model)
    check(count == study["checked"], "Eligibility count")
    shared = set.intersection(*(set(r) for r in test.values()))
    selected = None
    groups = 0
    modes = []
    for c in study["cells"]:
        w = c["window"]
        families = test[w]
        scores = {k: score(rows, model, p, sg) for k, rows in families.items()}
        if w == 50:
            verify_anchors(families, scores, model)
        for cohort, roster in (
            ("all", families.keys()),
            ("common", shared),
            ("new", families.keys() - test[50].keys() if w > 50 else set()),
        ):
            check(bool(roster) == bool(c[cohort]), "Cohort availability")
            if not roster:
                continue
            keys = sorted(roster)
            verify_group(c[cohort], keys, families, scores)
            counts = failure_modes(keys, families)
            check(len(keys) - counts["passAll"] == c[cohort]["model"]["positive"], "Mode totals")
            modes.append(dict(window=w, cohort=cohort, **counts))
            groups += 1
            if settings and (w, cohort) == (settings["window"], settings["cohort"]):
                selected = evidence(keys, families, scores, settings, study)
    result = dict(
        eligible=count,
        failureModes=modes,
        groups=groups,
        mixtures=groups * len(study["methods"]),
        testRows=sum(map(len, test[50].values())),
    )
    if output is not None:
        check(selected is not None, "Missing cohort")
        result["csv"] = publish(output, selected)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    print(json.dumps(audit(parser.parse_args().database)))

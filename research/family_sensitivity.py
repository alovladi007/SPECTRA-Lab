"""Audit composition gap spreads against sampling intensity in the PBE release.

Each reduced composition contributes one vote. The number of calculations in
the selected formation-energy window measures sampling intensity, not the
number of distinct structures. This sensitivity analysis uses no fitted model.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import csv
from itertools import groupby
from pathlib import Path
import sqlite3
import sys

from research.alexandria import digest
from research.checkpoints import frozen
from research.family_study import BINS, SPREADS, WINDOWS


def observe(rows, window):
    """Compute extrema from scratch for one window, including gapless anchors."""
    minimum = min((e for e, _, _ in rows if e is not None), default=None)
    if minimum is None:
        return None
    usable = [
        (gap, sg)
        for e, gap, sg in rows
        if e is not None and gap is not None and e - minimum <= window / 1000 + 1e-12
    ]
    if len(usable) < 2:
        return None
    gaps = [g for g, _ in usable]
    groups = {}
    for gap, sg in usable:
        if sg is not None and 1 <= sg <= 230:
            groups.setdefault(sg, []).append(gap)
    within = max((max(v) - min(v) for v in groups.values()), default=0.0)
    low, high = min(gaps), max(gaps)
    return (
        len(gaps),
        high >= 0.1,
        low < 0.1 <= high,
        bisect_right(SPREADS, high - low + 1e-12),
        bisect_right(SPREADS, within + 1e-12),
    )


def scan(db, linked, windows):
    # A disk-backed sort avoids millions of random lookups through the
    # non-covering family index. Contents of the input database stay immutable.
    query = """SELECT composition,formation,gap,sg FROM material NOT INDEXED
               ORDER BY composition"""
    counts = {window: Counter() for window in windows}
    total = families = 0
    for key, group in groupby(db.execute(query), key=lambda r: r[0]):
        rows = [r[1:] for r in group]
        total += len(rows)
        families += 1
        if families % 500000 == 0:
            print("Scanned", families, "compositions", file=sys.stderr, flush=True)
        if len(rows) < 2:
            continue
        elements = min(len(BINS), sum(ch.isupper() for ch in key))
        if not elements:
            raise ValueError("Invalid composition")
        for window, counter in counts.items():
            observation = observe(rows, window)
            if observation is not None:
                counter[(elements, key in linked, *observation)] += 1
    return counts, total, families


def reconcile(counts, total, families, study):
    if (sum(b["records"] for b in study["all"]), sum(b["compositions"] for b in study["all"])) != (
        total,
        families,
    ):
        raise ValueError("Different PBE population")
    if study["bins"] != BINS or study["spreads"] != SPREADS or study["windows"] != WINDOWS:
        raise ValueError("Different study grid")
    for window, cells in counts.items():
        actual = defaultdict(Counter)
        for (k, linked, _, positive, crosses, spread, same), n in cells.items():
            if same > spread or (spread and not positive) or (crosses and not positive):
                raise ValueError("Inconsistent gap flags")
            for scope in ("all", "linked") if linked else ("all",):
                row = actual[scope, k]
                row["compared"] += n
                row["positive"] += n * positive
                row["crosses"] += n * crosses
                for j in range(len(SPREADS)):
                    row["spread", j] += n * (spread > j)
                    row["withinGroup", j] += n * (same > j)
        for scope in ("all", "linked"):
            for k, group in enumerate(study[scope], 1):
                box = group["windows"][WINDOWS.index(window)]
                row = actual[scope, k]
                for field in ("compared", "positive", "crosses"):
                    if row[field] != box[field]:
                        raise ValueError(f"Different {scope} {field} in bin {k}, window {window}")
                for field in ("spread", "withinGroup"):
                    if [row[field, j] for j in range(len(SPREADS))] != box[field]:
                        raise ValueError(f"Different {scope} {field} in bin {k}, window {window}")


def verified_scan(database, windows):
    study = frozen("family_study")
    catalog = frozen("families")
    if catalog["links"] != study["links"]:
        raise ValueError("Different linked composition sources")
    if digest(database) != study["database"] or catalog["database"] != study["database"]:
        raise ValueError("Expected released Alexandria index")
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.execute("PRAGMA temp_store=FILE")
        counts, total, families = scan(db, set(catalog["keys"]), windows)
    reconcile(counts, total, families, study)
    print("Reconciled", total, "rows and", families, "compositions", file=sys.stderr)
    return counts, study["database"]


def strata(cells, threshold, positive_only, same_group):
    """Index paired totals and event counts by element bin and exact usable count."""
    j = SPREADS.index(threshold)
    table = defaultdict(Counter)
    for (elements, linked, n, positive, _, spread, same), count in cells.items():
        if positive_only and not positive:
            continue
        side = "linked" if linked else "unlinked"
        row = table[elements, n]
        row[side] += count
        row[side + "_events"] += count * ((same if same_group else spread) > j)
    return dict(sorted(table.items()))


def pool_by_elements(table):
    pooled = defaultdict(Counter)
    for (elements, _), row in table.items():
        pooled[elements].update(row)
    return pooled


def rates(table):
    """Standardize both groups to the same pooled composition weights."""
    shared = [r for r in table.values() if r["linked"] and r["unlinked"]]
    total = sum(r["linked"] + r["unlinked"] for r in shared)
    if not total:
        return None, None, None

    def percent(side):
        return (
            100
            * sum((r["linked"] + r["unlinked"]) * r[side + "_events"] / r[side] for r in shared)
            / total
        )

    linked = percent("linked")
    unlinked = percent("unlinked")
    return linked, unlinked, linked - unlinked


def summarize(table, minimum):
    if minimum < 1:
        raise ValueError("Minimum cohort size must be positive")
    supported = {k: r for k, r in table.items() if min(r["linked"], r["unlinked"]) >= minimum}
    # Separate loss of support from changing the standardization weights.
    baseline = rates(pool_by_elements(table))[2]
    restricted = rates(pool_by_elements(supported))[2]
    linked, unlinked, difference = rates(supported)
    return dict(
        linked_total=sum(r["linked"] for r in table.values()),
        unlinked_total=sum(r["unlinked"] for r in table.values()),
        linked_retained=sum(r["linked"] for r in supported.values()),
        unlinked_retained=sum(r["unlinked"] for r in supported.values()),
        shared_strata=len(supported),
        element_only_pp=baseline,
        retained_element_only_pp=restricted,
        matched_linked_pct=linked,
        matched_unlinked_pct=unlinked,
        matched_difference_pp=difference,
    )


def report(counts, thresholds, minimum=1, details=False):
    for window, cells in counts.items():
        for threshold in thresholds:
            for positive in (False, True):
                for same in (False, True):
                    settings = dict(
                        window_mev_per_atom=window,
                        spread_ev=threshold,
                        positive_only=int(positive),
                        within_space_group=int(same),
                        minimum_per_cohort=minimum,
                    )
                    table = strata(cells, threshold, positive, same)
                    if not details:
                        yield {**settings, **summarize(table, minimum)}
                        continue
                    for (k, n), r in table.items():
                        yield dict(
                            **settings,
                            elements=BINS[k - 1],
                            calculations=n,
                            linked=r["linked"],
                            linked_events=r["linked_events"],
                            unlinked=r["unlinked"],
                            unlinked_events=r["unlinked_events"],
                            retained=int(min(r["linked"], r["unlinked"]) >= minimum),
                        )


def write_csv(stream, rows):
    writer = None
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("--window", type=int, choices=WINDOWS, help="Formation window, meV/atom")
    p.add_argument("--spread", type=float, choices=SPREADS, help="Minimum gap spread, eV")
    p.add_argument("--minimum", type=int, default=1, help="Minimum per cohort per exact stratum")
    p.add_argument("--strata", action="store_true", help="Emit underlying stratum counts")
    p.add_argument("--output", type=Path, help="New CSV file (default stdout)")
    args = p.parse_args()
    if args.minimum < 1:
        p.error("--minimum must be positive")
    if args.output and args.output.exists():
        p.error("Output already exists")
    windows = WINDOWS if args.window is None else [args.window]
    thresholds = SPREADS if args.spread is None else [SPREADS[SPREADS.index(args.spread)]]
    counts, sha = verified_scan(args.database, windows)
    print("Alexandria SHA-256", sha, file=sys.stderr)
    rows = report(counts, thresholds, args.minimum, args.strata)
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as f:
            write_csv(f, rows)
    else:
        write_csv(sys.stdout, rows)


if __name__ == "__main__":
    main()

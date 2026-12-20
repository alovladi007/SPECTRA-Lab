"""Rebuild the fixed-roster alternative archive and replay formation sensitivity exports."""

import argparse
import csv
import json
import math
from itertools import groupby
from pathlib import Path

from research.alexandria import digest
from research.phase_concordance import compare
from research.phase_risk import CREDIT
from research.sources import ATLAS

OUTPUT = ATLAS / "phase_alternatives.json"
ARCHIVE = "3e1b90a04da800575b3a4fa2a7d58ce625c9d1542fba9386485663cbab17b019"
WINDOWS = (5, 10, 25, 50)
RADII = (0, 1, 5, 10, 25)
SCALES = (0, 10, 25, 50)
DEFAULT = dict(window=25, radius=5, scale=10)


def model_rows(expected):
    path = ATLAS / "phase_triage.json"
    if digest(path) != expected:
        raise ValueError("Unexpected test roster")
    return json.loads(path.read_bytes())["ranking"]


def build(agree, mixed):
    # The offline replay needs only the standard library and pinned atlas.
    from research.phase_transfer import MODEL
    from research.phase_triage import INPUTS

    ranking = model_rows(MODEL)
    held = {r["key"]: r for r in ranking}
    families = {}
    seen = set()
    for name, path in (("agree", agree), ("mixed", mixed)):
        if digest(path) != INPUTS[name]:
            raise ValueError("Unexpected SQL expansion " + name)
        with path.open(newline="") as stream:
            for key, group in groupby(csv.DictReader(stream), key=lambda r: r["composition"]):
                if key not in held:
                    continue
                rows = list(group)
                r = held[key]
                if key in families or rows[0]["id"] != r["id"] or len(rows) != r["n"]:
                    raise ValueError("Inconsistent membership " + key)
                values = []
                for row in rows:
                    e, g, d, h = (float(row[k]) for k in ("formation", "gap", "direct", "hull"))
                    hit = int(0.5 <= g <= 3 and 0 <= d - g <= 0.0500000001 and 0 <= h <= 0.05)
                    if hit != int(row["hit"]) or row["id"] in seen:
                        raise ValueError("Inconsistent decision or repeated ID")
                    seen.add(row["id"])
                    values.append([row["id"], e, hit])
                anchor = values[0]
                if (
                    anchor[1] != r["anchor"][0]
                    or not anchor[2]
                    or sum(v[2] for v in values) != r["hits"]
                ):
                    raise ValueError("Inconsistent anchor")
                if any(not 0 < (v[1] - anchor[1]) * 1000 <= 50 + 1e-9 for v in values[1:]):
                    raise ValueError("Invalid formation window")
                witness = next((v for v in values[1:] if not v[2]), values[1])
                if witness[:2] != [r["witness"][0], r["witness"][2]]:
                    raise ValueError("Witness mismatch")
                families[key] = values[1:]
    if set(families) != set(held) or len(seen) != 5504:
        raise ValueError("Missing test data")
    return dict(model=MODEL, inputs=INPUTS, rows={k: families[k] for k in sorted(families)})


def archive():
    if digest(OUTPUT) != ARCHIVE:
        raise ValueError("Unexpected alternative archive")
    return json.loads(OUTPUT.read_bytes())


def load():
    data = archive()
    rows = data["rows"]
    return {
        r["key"]: [[r["id"], r["anchor"][0], 1], *rows[r["key"]]] for r in model_rows(data["model"])
    }


def weight(d, window, scale):
    if d > window + 1e-9:
        return 0
    return math.exp(-d / scale) if scale else 1


def extrema(rows, window, radius, scale):
    # Independently accumulate lower/upper possible total weights for each class.
    passed = [1.0, 1.0, 1.0]
    failed = [0.0, 0.0, 0.0]
    for _, e, hit in rows[1:]:
        d = (e - rows[0][1]) * 1000
        totals = passed if hit else failed
        for i, offset in enumerate((radius, 0, -radius)):
            totals[i] += weight(max(0, d + offset), window, scale)
    return [v / (v + p) for v, p in zip(failed, reversed(passed), strict=True)]


def study(groups, window, radius, scale):
    if (
        any(type(v) is not int for v in (window, radius, scale))
        or window not in WINDOWS
        or radius not in RADII
        or scale not in SCALES
        or window + radius > 50
    ):
        raise ValueError("Unsupported tolerance scenario")
    rows = [dict(key=k, shares=extrema(groups[k], window, radius, scale)) for k in sorted(groups)]
    columns = list(zip(*(r["shares"] for r in rows), strict=True))
    return dict(
        n=len(rows),
        means=[math.fsum(v) / len(v) for v in columns],
        conflicts=[sum(x > 0 for x in v) for v in columns],
        atQuarter=[sum(x >= 0.25 for x in v) for v in columns],
        rows=rows,
    )


def replay(packet, groups=None):
    groups = load() if groups is None else groups
    settings = packet["settings"]
    if set(settings) != set(DEFAULT):
        raise ValueError("Unexpected settings")
    selected = packet["selected"]
    if selected not in groups:
        raise ValueError("Unknown composition")
    result = study(groups, **settings)
    source = archive()
    compare(
        packet,
        dict(
            schema="spectra.phase-bounds.v1",
            settings=settings,
            selected=selected,
            evidence=groups[selected],
            result=result,
            model=source["model"],
            archive=ARCHIVE,
            inputs=source["inputs"],
            credit=CREDIT,
            protocol="research/phase_bounds.md",
            units="Window, radius and scale in meV/atom. Scale 0 means equal weights. Evidence gives ID, formation in eV/atom and pass flag. Triples give minimum, nominal and maximum.",
        ),
    )
    return {k: v for k, v in result.items() if k != "rows"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", nargs=2, type=Path, metavar=("AGREE", "MIXED"))
    cli.add_argument("--write", action="store_true")
    cli.add_argument("export", nargs="?", type=Path)
    args = cli.parse_args()
    if args.csv:
        payload = (
            json.dumps(build(*args.csv), allow_nan=False, separators=(",", ":")) + "\n"
        ).encode()
        if args.write:
            OUTPUT.write_bytes(payload)
        elif OUTPUT.read_bytes() != payload:
            raise ValueError("Rebuild mismatch")
        print(digest(OUTPUT))
    elif args.write:
        cli.error("--write requires --csv")
    if args.export:
        print(replay(json.loads(args.export.read_bytes())))
    elif not args.csv:
        for b in RADII:
            result = study(load(), 25, b, 10)
            print(b, {k: v for k, v in result.items() if k != "rows"})

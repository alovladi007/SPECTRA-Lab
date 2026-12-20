"""Reproduce a Studio crystal page or complete portable screen from release data."""

import argparse
from contextlib import closing
import csv
from decimal import Decimal, InvalidOperation
import gzip
import json
import math
from pathlib import Path
import re
import sqlite3

from research.alexandria import digest
from research.sources import ATLAS

PAIRS = "Paired calculations"
PORTABLE = "On-hull index"
MOUNTED = "Full PBE database"
FIELDS = "id formula system sg gap direct hull formation shard ordinal composition".split()
UNITS = {"gap": "eV", "hull": "eV/atom", "direct_margin": "eV"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_json(raw):
    """Keep ambiguous fields out of screens, CSV mixtures and verification receipts."""

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate field {key}")
            result[key] = value
        return result

    def finite(text):
        value = float(text)
        require(math.isfinite(value), "Expected a finite number")
        return value

    try:
        return json.loads(raw, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep") from exc


def equal(a, b):
    """Allow JSON integer/float formatting differences, never booleans as numbers."""
    if isinstance(b, dict):
        return (
            isinstance(a, dict)
            and a.keys() == b.keys()
            and all(equal(a[k], v) for k, v in b.items())
        )
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if type(b) in (int, float):
        return type(a) in (int, float) and a == b
    return type(a) is type(b) and a == b


# Integer millielectronvolts keep the Studio grid exact for inclusive thresholds.
STEPS = {"gap_min": 50, "gap_max": 50, "direct_margin": 5, "max_hull": 5}
STUDIO_CREDIT = (
    "Alexandria PBE 2025.07.02 · Cavignac et al., doi:10.1088/2515-7639/ae6620 · "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ · SPECTRA projection and screening. "
    "JARVIS-DFT doi:10.6084/m9.figshare.6815699.v11 where linked."
)


def metadata(data):
    fields = {
        "source",
        "filters",
        "geometryFilter",
        "query",
        "units",
        "scope",
        "page",
        "offset",
        "limit",
        "more",
        "rows",
    }
    mounted = data["source"] == MOUNTED
    if not mounted:
        fields.update(("manifest", "audit"))
        if "sensitivity" in data:
            fields.add("sensitivity")
    # Minimal numerical inputs used by the release checks omit both labels.
    # Validate the two together whenever either is supplied.
    if "credit" in data or "provenance" in data:
        fields.update(("credit", "provenance"))
        source = (
            "Each file and SHA-256 comes from the mounted source table. Shard and ordinal start at zero."
            if mounted
            else "Bundled Alexandria manifest SHA-256. Shard and ordinal start at zero."
        )
        require(data.get("credit") == STUDIO_CREDIT, "Different attribution")
        require(data.get("provenance") == source, "Different provenance")
    require(set(data) == fields, "Unexpected or missing screen fields")


def slider_tick(field, value):
    n = round(value * 1000)
    require(n / 1000 == value and n % STEPS[field] == 0, f"Off-grid slider {field}")
    return n


def bounds(data):
    metadata(data)
    require(
        type(data["offset"]) is int and isinstance(data["rows"], list), "Invalid offset or records"
    )
    f = data["filters"]
    require(
        set(f) == {"gap_min", "gap_max", "direct_margin", "max_hull", "space_group", "element"},
        "Unexpected filter keys",
    )
    for key in ("gap_min", "gap_max", "direct_margin", "max_hull"):
        value = f[key]
        require(type(value) in (int, float) and 0 <= value <= 10, "Invalid " + key)
        slider_tick(key, value)
    require(0 <= f["gap_min"] <= f["gap_max"] <= 10, "Invalid gap window")
    require(0 <= f["direct_margin"] <= 1 and 0 <= f["max_hull"] <= 0.3, "Invalid margin")
    sg, element = f["space_group"], f["element"]
    require(sg is None or (type(sg) is int and 1 <= sg <= 230), "Invalid space group")
    require(
        element is None
        or (
            isinstance(element, str)
            and 2 <= len(element.encode("utf-16-le")) <= 4
            and element == element.strip()
        ),
        "Invalid element",
    )
    require(data["units"] == UNITS, "Inconsistent units")
    require(data["scope"] in ("cohort", "page"), "Unknown export scope")
    if data["scope"] == "page":
        page = data["page"]
        require(type(page) is int and page >= 0, "Invalid page number")
        require(data["limit"] == 30 and data["offset"] == page * 30, "Invalid page bounds")
    else:
        require(
            data["page"] is None and data["offset"] == 0 and data["limit"] is None,
            "Unexpected pagination for a cohort",
        )
    return f


def replay_portable(data, f):
    manifest = json.loads((ATLAS / "population.json").read_bytes())["manifest_sha256"]
    require(data["manifest"] == manifest, "Different Alexandria manifest")
    pairs = data["source"] == PAIRS
    q = data["query"]
    require(
        isinstance(q, str) and len(q.encode("utf-16-le")) <= 8192 and q == q.strip().lower(),
        "Unnormalized search term",
    )
    grade = data["geometryFilter"]
    if pairs:
        require(grade in ("all", "close", "loose", "unresolved"), "Unknown geometry class")
        geometry = json.loads((ATLAS / "geometry.json").read_bytes())
        rows = [r | geometry[r["id"]] for r in json.loads((ATLAS / "links.json").read_bytes())]
    else:
        require(grade is None and f["max_hull"] == 0, "Invalid on-hull screen")
        with gzip.open(ATLAS / "portable.json.gz", "rt", encoding="utf-8") as stream:
            rows = [dict(zip(FIELDS, r, strict=True)) for r in json.load(stream)]
    total = len(rows)
    stages = []

    def apply(key, label, test):
        nonlocal rows
        n = len(rows)
        rows = [row for row in rows if test(row)]
        stages.append(dict(key=key, label=label, remaining=len(rows), excluded=n - len(rows)))

    def gaps(row):
        return (row["gap"], row["opt"], row["mbj"]) if pairs else (row["gap"],)

    if pairs:
        apply("geometry", "Geometry", lambda r: grade == "all" or r["geometry"] == grade)
    apply(
        "query",
        "Formula or ID",
        lambda r: any(q in name.lower() for name in (r["id"], r["formula"], r.get("jid", ""))),
    )
    apply(
        "element",
        "Element",
        lambda r: not f["element"] or f["element"] in re.findall("[A-Z][a-z]?", r["composition"]),
    )
    apply(
        "space_group", "Space group", lambda r: not f["space_group"] or r["sg"] == f["space_group"]
    )
    if "sensitivity" in data:
        from research.screen_sensitivity import bundled

        require(data["scope"] == "cohort", "Sensitivity requires the complete bundled screen")
        expected_sensitivity = bundled(rows, f, not pairs)
        require(equal(data["sensitivity"], expected_sensitivity), "Slider sensitivity differs")
    apply(
        "gap",
        "All three band gaps" if pairs else "PBE gap",
        lambda r: min(gaps(r)) >= f["gap_min"] and max(gaps(r)) <= f["gap_max"],
    )
    apply(
        "hull",
        "Both hull energies" if pairs else "Reported hull",
        lambda r: 0 <= r["hull"] <= f["max_hull"] and r.get("reconstructed", 0) <= f["max_hull"],
    )
    apply(
        "direct",
        "Direct gap margin",
        lambda r: r["gap"] <= r["direct"] <= r["gap"] + f["direct_margin"] + 1e-10,
    )
    if pairs:
        rows.sort(key=lambda r: max(gaps(r)) - min(gaps(r)))
    expected = {
        "version": 1,
        "total": total,
        "matches": len(rows),
        "stages": stages,
        "compositions": len({r["composition"] for r in rows}),
        "ordering": (
            "Ascending three-gap spread, then original link order"
            if pairs
            else "Ascending PBE gap in original projection order"
        ),
        "directToleranceEV": 1e-10,
    }
    require(equal(data["audit"], expected), "Filter audit differs from the released collection")
    if data["scope"] == "page":
        start = data["offset"]
        require(start < len(rows), "No such results page")
        return rows[start : start + 30], len(rows) > start + 30
    return rows, False


MOUNTED_ROWS = """SELECT m.id, m.formula, m.composition, m.system, m.sg, m.gap, m.direct, m.hull,
             m.formation, m.shard, m.ordinal, s.file, s.sha256
             FROM material AS m{access} JOIN source AS s ON m.shard=s.shard
             WHERE m.gap BETWEEN :gap_min AND :gap_max AND m.hull BETWEEN 0 AND :max_hull
             AND m.direct BETWEEN m.gap AND m.gap+:direct_margin+1e-10
             AND (:space_group IS NULL OR m.sg=:space_group)
             AND (:element IS NULL OR instr('-'||m.system||'-','-'||:element||'-')>0)
             ORDER BY m.gap, m.hull, m.direct, m.rowid"""


def replay_mounted(data, f, db):
    require(data["scope"] == "page" and data["offset"] <= 10000, "Invalid mounted page")
    require(data["query"] == "" and data["geometryFilter"] is None, "Unsupported mounted filter")
    require(
        "manifest" not in data and "audit" not in data and "sensitivity" not in data,
        "Unexpected portable metadata",
    )
    require(
        f["element"] is None or re.fullmatch("[A-Z][a-z]?", f["element"]),
        "Invalid mounted element",
    )
    require(db is not None, "Use --db with the released Alexandria SQLite file")
    meta = json.loads(Path(__file__).with_name("asset_manifest.json").read_bytes())
    size, expected_digest = meta["database"]["alexandria.sqlite"]
    require(db.stat().st_size == size, "Different database size")
    require(digest(db) == expected_digest, "Different database")
    sql = MOUNTED_ROWS.format(access="") + " LIMIT 31 OFFSET :offset"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute(sql, f | {"offset": data["offset"]})]
    require(rows, "No such mounted page")
    return rows[:30], len(rows) > 30


def replay(data, db=None):
    require(data["source"] in (PAIRS, PORTABLE, MOUNTED), "Unknown collection")
    f = bounds(data)
    if data["source"] == MOUNTED:
        expected, more = replay_mounted(data, f, db)
    else:
        expected, more = replay_portable(data, f)
    require(data["more"] is more, "Inconsistent page continuation")
    require(len(data["rows"]) == len(expected), "Record count mismatch")
    for index, (actual, wanted) in enumerate(zip(data["rows"], expected, strict=True)):
        require(equal(actual, wanted), f"Record or ordering mismatch at zero-based index {index}")
    return len(expected)


def check_table(data, path):
    """Compare CSV fields with a replayed screen, including nulls, units and source order."""
    fields = [
        ("id", "id"),
        ("formula", "formula"),
        ("composition", "composition"),
        ("sg", "sg"),
        ("gap_eV", "gap"),
        ("direct_eV", "direct"),
        ("hull_eV_atom", "hull"),
        ("shard", "shard"),
        ("ordinal", "ordinal"),
    ]
    if data["source"] == PAIRS:
        fields.extend(
            [
                ("jid", "jid"),
                ("opt_eV", "opt"),
                ("mbj_eV", "mbj"),
                ("prior_eV_atom", "prior"),
                ("current_eV_atom", "current"),
                ("reconstructed_eV_atom", "reconstructed"),
                ("geometry", "geometry"),
                ("volume_ratio", "volume_ratio"),
                ("mixture_json", "mixture"),
            ]
        )
    else:
        fields.extend([("system", "system"), ("formation_eV_atom", "formation")])
    if data["source"] == MOUNTED:
        fields.extend([("file", "file"), ("sha256", "sha256")])
    else:
        fields.append(("manifest_sha256", "manifest"))

    def matches(value, expected):
        if expected is None:
            return value == ""
        if isinstance(expected, str):
            return value == expected
        if isinstance(expected, list):
            return equal(read_json(value), expected)
        return bool(
            re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value)
        ) and Decimal(value) == Decimal(str(expected))

    with path.open("r", encoding="utf-8", newline="") as f:
        rows = csv.reader(f, strict=True)
        require(next(rows, None) == [name for name, _ in fields], "Unexpected CSV header")
        for line, record in enumerate(data["rows"], 2):
            cells = next(rows, None)
            require(
                cells is not None and len(cells) == len(fields),
                f"Missing row or field at CSV line {line}",
            )
            for (name, key), value in zip(fields, cells, strict=True):
                expected = data["manifest"] if key == "manifest" else record[key]
                require(matches(value, expected), f"Different {name} at CSV line {line}")
        require(next(rows, None) is None, "Extra CSV records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--csv", type=Path, help="Check a companion Studio table in the same order")
    args = parser.parse_args()
    try:
        report = read_json(args.export.read_bytes())
        count = replay(report, args.db)
        if args.csv:
            check_table(report, args.csv)
        print(
            "Verified",
            count,
            "rows in",
            report["source"],
            report["scope"],
            "and CSV" if args.csv else "",
        )
    except (
        OSError,
        TypeError,
        ValueError,
        KeyError,
        sqlite3.Error,
        csv.Error,
        InvalidOperation,
    ) as exc:
        parser.error(str(exc))

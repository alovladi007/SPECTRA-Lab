"""Reconcile the linked population, every alternative and full-index counts."""

from contextlib import closing
import json
import math
import sqlite3

from research.family_catalog import FIELDS, TARGET, BASE
from research.family_study import accumulate, empty, BINS, WINDOWS, SPREADS, EPS
from research.alexandria import digest
from research.sources import ATLAS


def check_counts(summary):
    total = summary["records"]
    missing = (summary["missingFormation"], summary["missingGap"])
    if not (
        max(missing) <= summary["missingEither"] <= min(total, sum(missing))
        and 0 <= summary["maxRecords"] <= total
        and 0 <= summary["compositions"] <= total
    ):
        raise ValueError("Inconsistent family coverage")
    previous = {}
    for _, box in zip(WINDOWS, summary["windows"], strict=True):
        if not (
            0
            <= box["crosses"]
            <= box["positive"]
            <= box["compared"]
            <= box["represented"]
            <= summary["compositions"]
            and box["compared"] + box["represented"]
            <= box["records"]
            <= total - summary["missingEither"]
        ):
            raise ValueError("Inconsistent PBE energy window")
        for k in ["spread", "withinGroup"]:
            if len(box[k]) != len(SPREADS) or box[k] != sorted(box[k], reverse=True):
                raise ValueError("Invalid gap threshold counts")
        for a, b in zip(box["spread"], box["withinGroup"], strict=True):
            if not 0 <= b <= a <= box["positive"]:
                raise ValueError("Inconsistent space-group counts")
        counts = {}
        for key, value in box.items():
            for i, v in enumerate(value if isinstance(value, list) else [value]):
                if type(v) is not int or v < previous.get((key, i), 0):
                    raise ValueError("Counts cannot fall as the window widens")
                counts[key, i] = v
        previous = counts


def check_families(dbfile=None):
    data = json.loads(TARGET.read_bytes())
    study = json.loads((ATLAS / "family_study.json").read_bytes())
    pop = json.loads((ATLAS / "population.json").read_bytes())
    links = json.loads((ATLAS / "links.json").read_bytes())
    sha = json.loads((BASE / "release.json").read_bytes())["database_sha256"]
    if (
        study["database"] != sha
        or data["database"] != sha
        or not study["links"] == data["links"] == digest(ATLAS / "links.json")
        or data["script"] != digest(BASE / "family_catalog.py")
        or study["script"] != digest(BASE / "family_study.py")
        or study["bins"] != BINS
        or study["windows"] != WINDOWS
        or study["spreads"] != SPREADS
        or sum(v["records"] for v in study["all"]) != pop["rows"]
        or sum(v["compositions"] for v in study["all"]) != pop["composition_count"]
    ):
        raise ValueError("Family source mismatch")
    keys = sorted({r["composition"] for r in links})
    offsets, cols = data["offsets"], data["columns"]
    if (
        keys != data["keys"]
        or len(keys) != 4123
        or len(offsets) != len(keys) + 1
        or offsets[0] != 0
        or offsets[-1] != 24796
        or set(cols) != set(FIELDS)
        or any(len(col) != offsets[-1] for col in cols.values())
    ):
        raise ValueError("Invalid family catalog layout")
    index = {}
    linked = [empty() for _ in BINS]
    for j, key in enumerate(keys):
        if offsets[j] >= offsets[j + 1]:
            raise ValueError("Empty family")
        rows = []
        for i in range(offsets[j], offsets[j + 1]):
            mid = f"agm{cols['id'][i]:09d}"
            if (
                mid in index
                or not 1 <= cols["sg"][i] <= 230
                or not 0 <= cols["gap"][i] <= cols["direct"][i]
                or not math.isfinite(cols["formation"][i])
                or not math.isfinite(cols["hull"][i])
            ):
                raise ValueError("Invalid family member")
            index[mid] = (key, i)
            rows.append((cols["sg"][i], cols["gap"][i], cols["formation"][i]))
        bucket = min(5, sum(ch.isupper() for ch in key)) - 1
        accumulate(linked[bucket], rows)
    for item in links:
        key, i = index[item["id"]]
        if key != item["composition"] or any(
            cols[k][i] != item[k] for k in FIELDS[1:] if k in item
        ):
            raise ValueError(f"Changed paired source {item['id']}")
    if linked != study["linked"]:
        raise ValueError("Linked counts disagree with the full scan")
    for _, group, subset in zip(BINS, study["all"], linked, strict=True):
        check_counts(group)
        check_counts(subset)
        if group["records"] < subset["records"] or group["compositions"] < subset["compositions"]:
            raise ValueError("Subset exceeds source population")
    if dbfile:
        uri = dbfile.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            # The smallest spread is 0.1 eV. Confirm that rounding at the
            # boundary cannot admit a spread without a gap of at least 0.1.
            if db.execute(
                "SELECT 1 FROM material WHERE gap < 0 OR (gap >= ? AND gap < 0.1) LIMIT 1",
                (0.1 - EPS,),
            ).fetchone():
                raise ValueError("Cannot use the positive-gap denominator")
            for j, key in enumerate(keys):
                fetched = db.execute(
                    """SELECT id,sg,gap,direct,hull,formation,shard,ordinal FROM material
                       WHERE composition=? ORDER BY formation,id""",
                    (key,),
                )
                for i, record in zip(range(offsets[j], offsets[j + 1]), fetched, strict=True):
                    if record[0] != f"agm{cols['id'][i]:09d}" or any(
                        cols[field][i] != v for field, v in zip(FIELDS[1:], record[1:], strict=True)
                    ):
                        raise ValueError(f"Wrong SQLite family {key}")

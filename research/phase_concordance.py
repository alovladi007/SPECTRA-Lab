"""Independent replay of the matched PBE and JARVIS gap-order study."""

import argparse
import json
import math
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from itertools import permutations
from pathlib import Path

from research.alexandria import digest
from research.phase_risk import DATABASE
from research.sources import ATLAS

INPUTS = {
    "links": "2037a9e78e10f9801ea37917ffaf58540cc47075781f35d18d2ab52640b93714",
    "geometry": "c782053d7e5d0d49261f932b3ef924d24f3c1b499384e385832e278a095e7c5c",
    "families": "d7d08a221594ce8574386aaaa93c42ad9dfa0b01f1fba264582f04b5a8efa473",
}
CREDIT = (
    "Alexandria PBE 2025.07.02, Cavignac et al., doi:10.1088/2515-7639/ae6620, "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. NIST JARVIS-DFT "
    "https://jarvis.nist.gov/ (Figshare 38521619 and 64391379). "
    "SPECTRA matched structures and compared within-composition gap differences."
)
GRADES = ("close", "matched", "all")
WINDOWS = (0, 50, 100, 200)
LIMITS = (0.05, 0.1, 0.5)
DEFAULT = dict(grade="close", window=0, separation=0.1)
FIELDS = ("id", "jid", "sg", "gap", "opt", "mbj", "shard", "ordinal")


def read_inputs(database=None):
    data = {}
    for name, expected in INPUTS.items():
        path = ATLAS / (name + ".json")
        if digest(path) != expected:
            raise ValueError("Unexpected input " + name)
        data[name] = json.loads(path.read_bytes())
    catalog = data["families"]
    columns = catalog["columns"]
    families = defaultdict(dict)
    for j, key in enumerate(catalog["keys"]):
        for i in range(catalog["offsets"][j], catalog["offsets"][j + 1]):
            mid = f'agm{columns["id"][i]:09d}'
            families[key][mid] = tuple(
                columns[k][i]
                for k in ("sg", "formation", "gap", "direct", "hull", "shard", "ordinal")
            )
    if database:
        if digest(database) != DATABASE:
            raise ValueError("Unexpected PBE database")
        with closing(
            sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("CREATE TEMP TABLE wanted(k TEXT PRIMARY KEY)")
            db.executemany("INSERT INTO wanted VALUES (?)", [(k,) for k in families])
            actual = defaultdict(dict)
            for key, mid, *values in db.execute(
                """SELECT composition,id,sg,formation,gap,direct,hull,shard,ordinal
                FROM material NOT INDEXED WHERE composition IN (SELECT k FROM wanted)"""
            ):
                actual[key][mid] = tuple(values)
            if actual != families:
                raise ValueError("Family catalog differs from SQLite")
            print(
                "SQLite verified",
                len(actual),
                "families and",
                sum(map(len, actual.values())),
                "rows",
            )
    groups = defaultdict(list)
    for link in data["links"]:
        key, mid = link["composition"], link["id"]
        row = families[key][mid]
        if (row[0], *row[2:]) != tuple(
            link[k] for k in ("sg", "gap", "direct", "hull", "shard", "ordinal")
        ):
            raise ValueError("Broken crosswalk " + mid)
        groups[key].append(
            {**{k: link[k] for k in FIELDS}, **data["geometry"][mid], "formation": row[1]}
        )
    result = {}
    for key, rows in groups.items():
        energies = [v[1] for v in families[key].values()]
        result[key] = (None if None in energies else min(energies), rows)
    return result


def select(groups, grade, window, separation):
    if (
        grade not in GRADES
        or type(window) is not int
        or window not in WINDOWS
        or separation not in LIMITS
    ):
        raise ValueError("Unsupported comparison")
    pairs = []
    for key, (minimum, rows) in sorted(groups.items()):
        if window and minimum is None:
            continue
        eligible = [
            r
            for r in rows
            if (
                grade == "all"
                or r["geometry"] == "close"
                or (grade == "matched" and r["geometry"] == "loose")
            )
            and (not window or 1000 * (r["formation"] - minimum) <= window + 1e-9)
        ]
        if len(eligible) < 2:
            continue
        # Exhaustively scan oriented pairs independently of Studio's endpoint search.
        a, b = max(
            permutations(eligible, 2),
            key=lambda ab: (ab[1]["gap"] - ab[0]["gap"], -ab[0]["sg"], -ab[1]["sg"]),
        )
        if b["gap"] - a["gap"] >= separation - 1e-10:
            pairs.append(
                dict(
                    key=key,
                    system="-".join(re.findall("[A-Z][a-z]?", key)),
                    minimum=minimum,
                    low=a,
                    high=b,
                )
            )
    return pairs


def random_words(seed):
    while True:
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        yield seed


def interval(values):
    values.sort()

    def percentile(q):
        i = (len(values) - 1) * q
        j = int(i)
        return values[j] + (values[j + 1] - values[j]) * (i - j)

    return [percentile(0.025), percentile(0.975)]


def uncertainty(groups):
    if len(groups) < 10:
        return None
    rows = [groups[k] for k in sorted(groups)]
    rng = random_words(8219)
    scores = [[], [], []]
    for _ in range(2000):
        n = opt = mbj = 0
        for _ in rows:
            size, x, y = rows[(next(rng) * len(rows)) >> 32]
            n += size
            opt += x
            mbj += y
        for output, v in zip(scores, (opt, mbj, mbj - opt), strict=True):
            output.append(v / n)
    rng = random_words(8221)
    centered = [2 * x - n for n, x, _ in rows]
    observed = sum(centered)
    exceed = 0
    for _ in range(4999):
        exceed += sum(v if next(rng) >= 2**31 else -v for v in centered) >= observed
    return dict(
        opt=interval(scores[0]),
        mbj=interval(scores[1]),
        difference=interval(scores[2]),
        tail=(1 + exceed) / 5000,
    )


def summary(pairs):
    groups = defaultdict(lambda: [0, 0, 0])
    result = {"n": len(pairs)}
    for j, field in enumerate(("opt", "mbj"), 1):
        errors = []
        signs = []
        for pair in pairs:
            a, b = pair["low"], pair["high"]
            delta = b[field] - a[field]
            errors.append(abs(delta - (b["gap"] - a["gap"])))
            sign = (delta > 0) - (delta < 0)
            signs.append(sign)
            row = groups[pair["system"]]
            row[0] += int(j == 1)
            row[j] += (sign + 1) / 2
        result[field] = dict(
            same=signs.count(1),
            reversed=signs.count(-1),
            tied=signs.count(0),
            score=(1 + sum(signs) / len(signs)) / 2 if signs else None,
            mae=math.fsum(errors) / len(errors) if errors else None,
        )
    return dict(**result, systems=len(groups), uncertainty=uncertainty(groups))


def compare(got, expected, path="packet"):
    if type(expected) is dict:
        if type(got) is not dict or set(got) != set(expected):
            raise ValueError(path + " fields")
        for key in expected:
            compare(got[key], expected[key], path + "." + key)
    elif type(expected) is list:
        if type(got) is not list or len(got) != len(expected):
            raise ValueError(path + " length")
        for i, (a, b) in enumerate(zip(got, expected, strict=True)):
            compare(a, b, f"{path}[{i}]")
    elif type(expected) in (int, float):
        if type(got) not in (int, float) or not math.isfinite(got) or abs(got - expected) > 1e-11:
            raise ValueError(path + " number")
    elif got != expected:
        raise ValueError(path + " value")


def replay(packet, groups=None):
    settings = packet["settings"]
    if set(settings) != set(DEFAULT):
        raise ValueError("Invalid settings")
    pairs = select(read_inputs() if groups is None else groups, **settings)
    key = packet["selected"]
    if (pairs and key not in {p["key"] for p in pairs}) or (not pairs and key is not None):
        raise ValueError("Invalid selected composition")
    result = summary(pairs)
    compare(
        packet,
        dict(
            schema="spectra.phase-concordance.v1",
            credit=CREDIT,
            inputs=INPUTS,
            settings=settings,
            selected=key,
            summary=result,
            pairs=pairs,
            units="Gaps in eV, formation and minimum in eV/atom. Window in meV/atom, 0 means unrestricted.",
            protocol="research/phase_concordance.md",
        ),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", nargs="?", type=Path)
    parser.add_argument("--database", type=Path)
    args = parser.parse_args()
    groups = read_inputs(args.database)
    if args.export:
        print(json.dumps(replay(json.loads(args.export.read_bytes()), groups)))
    else:
        for grade, window in [("close", w) for w in WINDOWS] + [("matched", 0), ("all", 0)]:
            print(
                grade, window, json.dumps(summary(select(groups, grade, window, 0.1))), flush=True
            )

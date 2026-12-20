"""Verify every exported phase-study field. Optionally expand the selected outcome using SQLite."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

from research.alexandria import digest
from research.phase_risk import DATABASE
from research.replay_numeric import check, compare
from research.sources import ATLAS

SOURCE = ATLAS / "phase_risk.json"
MATRIX = (
    "Rows are the previous window, columns the selected window. First window has no transitions."
)
SCOPE = (
    "Composition counts cover the selected PBE stratum. Example rows span 0–200 meV/atom. "
    "Shards and ordinals start at zero. Calculations may repeat structures."
)


def example(rows, rule, window):
    if not rows:
        return []
    baseline = min(Decimal(str(r[2])) for r in rows)
    result = []
    for key, sg, formation, gap, direct, hull, shard, ordinal in rows:
        relative = (Decimal(str(formation)) - baseline) * 1000
        _, lo, hi, maximum, margin = rule
        reasons = []
        if gap is None or hull is None or (margin is not None and direct is None):
            reasons.append("Unknown")
        else:
            if gap < lo or (hi is not None and gap > hi):
                reasons.append("Gap")
            if not 0 <= hull <= maximum:
                reasons.append("Hull")
            if margin is not None and not 0 <= Decimal(str(direct)) - Decimal(str(gap)) <= Decimal(
                str(margin)
            ):
                reasons.append("Directness")
        result.append(
            dict(
                id=key,
                sg=sg,
                formation=formation,
                gap=gap,
                direct=direct,
                hull=hull,
                shard=shard,
                ordinal=ordinal,
                relative=float(relative),
                inside=relative <= window,
                result=" + ".join(reasons) or "Pass",
            )
        )
    return result


def replay(packet, data=None):
    if data is None:
        data = json.loads(SOURCE.read_bytes())
    check(data["database"] == DATABASE and data["version"] == 1, "Unsupported source")
    settings = packet["settings"]
    check(set(settings) == {"screen", "bin", "step", "kind", "key"}, "Settings fields")
    s, b, w, k, key = (settings[x] for x in ("screen", "bin", "step", "kind", "key"))
    for index, low, maximum in (
        (s, 0, len(data["screens"])),
        (b, -1, len(data["bins"])),
        (w, 0, len(data["windows"])),
    ):
        check(type(index) is int and low <= index < maximum, "Invalid study index")
    check(k in ("mixed", "agree") and type(key) is str, "Invalid example")
    groups = data["cells"][s] if b == -1 else [data["cells"][s][b]]
    series = []
    for i, window in enumerate(data["windows"]):
        cells = [group[i] for group in groups]
        counts = [sum(col) for col in zip(*(c["counts"] for c in cells), strict=True)]
        matrix = [sum(col) for col in zip(*(c["transitions"] for c in cells), strict=True)]
        transitions = [matrix[j : j + 5] for j in range(0, 25, 5)]
        if i:
            check(list(map(sum, transitions)) == series[-1]["counts"], "Transition origins")
            check(
                list(map(sum, zip(*transitions, strict=True))) == counts, "Transition destinations"
            )
        _, single, agree, mixed, _ = counts
        alternatives = agree + mixed
        series.append(
            dict(
                window=window,
                counts=counts,
                transitions=transitions,
                rows=sum(c["rows"] for c in cells),
                passes=sum(c["passes"] for c in cells),
                multiGroup=sum(c["multiGroup"] for c in cells),
                single=single,
                agree=agree,
                mixed=mixed,
                alternatives=alternatives,
                conflicts=mixed / alternatives if alternatives else None,
                newlyMixed=matrix[8] + matrix[13] if i else None,
                examples={
                    kind: [v for c in cells for v in c["examples"][kind]]
                    for kind in ("agree", "mixed")
                },
            )
        )
    choices = series[w]["examples"][k]
    check(key in choices if choices else key == "", "Example selection")
    rule = data["screens"][s]
    window = data["windows"][w]
    expected = dict(
        schema="spectra.phase-risk.v1",
        credit=data["credit"],
        database=DATABASE,
        manifest=data["manifest"],
        settings=settings,
        states=data["states"],
        window=window,
        units=dict(
            gap="eV",
            direct="eV",
            formation="eV/atom",
            hull="eV/atom",
            relative="meV/atom",
            window="meV/atom",
        ),
        rule=dict(zip(("name", "gapMin", "gapMax", "hullMax", "directMargin"), rule, strict=True)),
        elements="All" if b == -1 else data["bins"][b],
        matrix=MATRIX,
        scope=SCOPE,
        series=series,
        example=example(data["examples"][key] if key else [], rule, window),
    )
    compare("study", packet, expected)
    return expected


# Independent aggregation with SQL windows. The partition includes ALL rows,
# including calculations that fail the screen and those with missing energies.
QUERY = """
WITH possible AS MATERIALIZED (
 SELECT DISTINCT composition FROM material NOT INDEXED
 WHERE gap>=:lo AND (:hi IS NULL OR gap<=:hi) AND hull BETWEEN 0 AND :ceiling
       AND (:margin IS NULL OR direct BETWEEN gap AND gap+:margin+1e-10)
       AND (:elements=-1 OR MIN(4,length(system)-length(replace(system,'-','')))=:elements)
), source AS (
 SELECT composition,id,sg,formation,gap,direct,hull,shard,ordinal,
        MIN(formation) OVER family AS baseline,
        COUNT(*) OVER family - COUNT(formation) OVER family AS missing
 FROM material NOT INDEXED
 WHERE composition IN (SELECT composition FROM possible)
 WINDOW family AS (PARTITION BY composition)
), decisions AS (
 SELECT *, CASE
    WHEN gap IS NULL OR hull IS NULL OR (:margin IS NOT NULL AND direct IS NULL) THEN NULL
    ELSE gap>=:lo AND (:hi IS NULL OR gap<=:hi) AND hull BETWEEN 0 AND :ceiling
         AND (:margin IS NULL OR direct BETWEEN gap AND gap+:margin+1e-10)
    END AS hit
 FROM source WHERE missing=0 AND (formation-baseline)*1000 <= :window+1e-9
), counted AS (
 SELECT *,COUNT(*) OVER family AS n,COUNT(hit) OVER family AS known,SUM(hit) OVER family AS hits
 FROM decisions WINDOW family AS (PARTITION BY composition)
)
SELECT composition,id,sg,formation,gap,direct,hull,shard,ordinal,hit,n,hits
FROM counted WHERE n=known AND n>1 AND hits>0 AND
 ((:kind='agree' AND hits=n) OR (:kind='mixed' AND hits<n))
ORDER BY composition,formation,id
"""


def expand(verified, path, output):
    check(digest(path) == DATABASE, "Unexpected database digest")
    check(not output.exists(), "Choose a new output file")
    settings = verified["settings"]
    kind = settings["kind"]
    rule = verified["rule"]
    params = dict(
        elements=settings["bin"],
        margin=rule["directMargin"],
        lo=rule["gapMin"],
        hi=rule["gapMax"],
        ceiling=rule["hullMax"],
        window=verified["window"],
        kind=kind,
    )
    target = verified["series"][settings["step"]][kind]
    previous = None
    keys = rows = 0
    temp = None
    try:
        with (
            closing(
                sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            ) as db,
            NamedTemporaryFile(
                mode="w", encoding="utf8", newline="", delete=False, dir=output.parent
            ) as f,
        ):
            temp = Path(f.name)
            db.execute("PRAGMA temp_store=FILE")
            writer = csv.writer(f, lineterminator="\n")
            cur = db.execute(QUERY, params)
            writer.writerow([col[0] for col in cur.description])
            for row in cur:
                keys += row[0] != previous
                previous = row[0]
                rows += 1
                writer.writerow(row)
        check(keys == target, "SQL composition count differs from Studio")
        # A hard link fails atomically if another process already used the name.
        output.hardlink_to(temp)
        return dict(compositions=keys, rows=rows, sha256=digest(output))
    finally:
        if temp:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if bool(args.database) != bool(args.csv):
        parser.error("Use --database and --csv together")
    verified = replay(json.loads(args.packet.read_bytes()))
    print("Verified", verified["settings"])
    if args.csv:
        print(json.dumps(expand(verified, args.database, args.csv)))

"""Expand a verified Full PBE database page with a local copy of the pinned index.

No credentials, server requests or writes to the source index are needed.
"""

import argparse
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

from research.alexandria import MANIFEST, digest
from research.replay_screen import MOUNTED, MOUNTED_ROWS, equal, read_json, replay, require
from research.sources import ATLAS

FIELDS = (
    "id",
    "formula",
    "composition",
    "system",
    "sg",
    "gap",
    "direct",
    "hull",
    "formation",
    "shard",
    "ordinal",
    "file",
    "sha256",
)
CREDIT = (
    "Alexandria PBE 2025.07.02, Cavignac et al., doi:10.1088/2515-7639/ae6620. "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ · "
    "SPECTRA scalar projection filtered and ordered by Studio settings."
)


class CSVStream:
    """Hash the same UTF-8 bytes used for the export or verification pass."""

    def __init__(self, output):
        self.output = output
        self.size = 0
        self.sha = hashlib.sha256()

    def write(self, text):
        data = text.encode("utf-8")
        if self.output is not None:
            self.output.write(data)
        self.sha.update(data)
        self.size += len(data)
        return len(text)


def summarize(rows, sources, anchor, output):
    stream = CSVStream(output)
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    expected_fields = set(FIELDS)
    counts = [0] * len(sources)
    first = last = None
    offset = anchor["offset"]
    sample = anchor["rows"]
    total = missing = 0
    # Keep the distinct-composition set on disk when a selection grows large.
    with closing(sqlite3.connect("")) as seen:
        seen.execute("PRAGMA cache_size=-4096")
        seen.execute("CREATE TABLE keys (composition TEXT PRIMARY KEY) WITHOUT ROWID")
        for record in rows:
            row = dict(record)
            require(row.keys() == expected_fields, "Unexpected projection fields")
            shard = row["shard"]
            require(type(shard) is int and 0 <= shard < len(sources), "Unknown shard")
            source = sources[shard]
            require(
                row["sha256"] == source["sha256"]
                and row["file"] == source["file"]
                and type(row["ordinal"]) is int
                and 0 <= row["ordinal"] < source["rows"],
                f"Source differs at row {total}",
            )
            if offset <= total < offset + len(sample):
                require(equal(row, sample[total - offset]), f"Page mismatch at row {total}")
            seen.execute("INSERT OR IGNORE INTO keys VALUES (?)", (row["composition"],))
            writer.writerow([row[k] for k in FIELDS])
            counts[shard] += 1
            if not total:
                first = row["id"]
            last = row["id"]
            total += 1
            missing += int(row["formation"] is None)
        distinct = seen.execute("SELECT count(*) FROM keys").fetchone()[0]
    require(total >= offset + len(sample), "Missing anchor page")
    require(anchor["more"] is (total > offset + len(sample)), "Wrong continuation flag")
    return dict(
        calculations=total,
        compositions=distinct,
        missing_formation=missing,
        first_id=first,
        last_id=last,
        by_shard=counts,
        bytes=stream.size,
        sha256=stream.sha.hexdigest(),
    )


def generate(db, data, raw, out):
    manifest = digest(MANIFEST)
    population = json.loads((ATLAS / "population.json").read_bytes())
    require(manifest == population["manifest_sha256"], "Different source manifest")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
        con.row_factory = sqlite3.Row
        # A complete release scan avoids large numbers of random material-page
        # reads on small machines. Keep the interactive page query indexed.
        con.execute("PRAGMA temp_store=FILE")
        cursor = con.execute(MOUNTED_ROWS.format(access=" NOT INDEXED"), data["filters"])
        require(tuple(c[0] for c in cursor.description) == FIELDS, "Unexpected database columns")
        stats = summarize(cursor, json.loads(MANIFEST.read_bytes()), data, out)
    pinned = json.loads(Path(__file__).with_name("asset_manifest.json").read_bytes())
    return dict(
        version=1,
        source=MOUNTED,
        credit=CREDIT,
        database_sha256=pinned["database"]["alexandria.sqlite"][1],
        manifest_sha256=manifest,
        page_sha256=hashlib.sha256(raw).hexdigest(),
        anchor_offset=data["offset"],
        anchor_rows=len(data["rows"]),
        filters=data["filters"],
        fields=list(FIELDS),
        units=dict(gap="eV", direct="eV", hull="eV/atom", formation="eV/atom"),
        ordering="gap, hull, direct, SQLite rowid (ascending)",
        direct_tolerance_eV=1e-10,
        **stats,
    )


def run(page, db, directory, *, verify=False):
    raw = page.read_bytes()
    data = read_json(raw)
    require(data["source"] == MOUNTED and data["scope"] == "page", "Use a Full PBE database page")
    if not verify and directory.exists():
        raise FileExistsError(directory)
    target = directory / "calculations.csv"
    report = directory / "receipt.json"
    if verify:
        saved = read_json(report.read_bytes())
        require(isinstance(saved, dict), "Invalid receipt")
        require(
            target.stat().st_size == saved["bytes"] and digest(target) == saved["sha256"],
            "CSV bytes differ from receipt",
        )
    info = db.stat()
    # Verify the release SHA-256, numeric bounds, source, requested page and continuation.
    replay(data, db)

    def unchanged():
        now = db.stat()
        require(
            (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            == (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns),
            "Source changed during export",
        )

    if verify:
        expected = generate(db, data, raw, None)
        unchanged()
        require(equal(saved, expected), "Receipt differs from full replay")
        return expected

    directory.mkdir()
    created = []
    try:
        with target.open("xb") as out:
            created.append(target)
            result = generate(db, data, raw, out)
        unchanged()
        with report.open("x", encoding="utf-8", newline="\n") as f:
            created.append(report)
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
        return result
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path, help="Studio JSON from Export page")
    parser.add_argument("database", type=Path, help="Pinned Alexandria SQLite file")
    parser.add_argument(
        "directory", type=Path, help="New output directory or existing one to verify"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Reproduce every row and compare with saved files"
    )
    args = parser.parse_args()
    try:
        result = run(args.page, args.database, args.directory, verify=args.verify)
    except (KeyError, TypeError, ValueError, OverflowError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    action = "Verified" if args.verify else "Exported"
    print(
        f"{action} {result['calculations']:,} rows across {result['compositions']:,} compositions"
    )
    print("CSV SHA-256", result["sha256"])

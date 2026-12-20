"""Read-only inventory for the existing SPECTRA restore command.

Count bytes of verified output and consecutive usable parts. File sizes alone
never establish that a model can be reused. Do not read remote objects, open
the database engine, or create an output directory.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import shutil

from research.restore_assets import DESTINATIONS, complete, path_under


def prefix(tmp, parts):
    """Match assemble's truncation point after an interrupted transfer."""
    if tmp.is_symlink():
        raise ValueError("Partial output is a symbolic link")
    if not tmp.exists():
        return 0, 0
    if not tmp.is_file() or tmp.stat().st_nlink != 1:
        raise ValueError("Partial output must be a private regular file")
    count = size = 0
    with tmp.open("rb") as f:
        for _, length, sha in parts:
            data = f.read(length)
            if len(data) != length or hashlib.sha256(data).hexdigest() != sha:
                break
            count += 1
            size += length
    return count, size


def inspect(output, filename, size, digest, parts):
    entry = dict(path=filename, size=size, reusable_bytes=0, source_bytes=0, source_parts=0)
    try:
        file = path_under(output, filename)
        # An ordinary file in the parent chain prevents directory creation.
        for parent in file.parents:
            if parent.exists():
                if not parent.is_dir():
                    raise ValueError("The output parent is not a directory")
                break
        if complete(file, size, digest):
            return dict(entry, state="verified", reusable_bytes=size)
        if not parts:
            return dict(entry, state="extract")
        count, saved = prefix(file.with_name(file.name + ".spectra-partial"), parts)
        return dict(
            entry,
            state="resume" if count else "assemble",
            reusable_bytes=saved,
            source_parts=len(parts) - count,
            source_bytes=size - saved,
        )
    except (OSError, ValueError) as exc:
        return dict(entry, state="blocked", reason=str(exc))


def plan(manifest, output: Path, selection="all"):
    """Calculate remaining work without probing the network or changing files."""
    entries = []
    if selection in ("database", "all"):
        for name, (size, sha) in manifest["database"].items():
            entries.append(inspect(output, "pbe/" + name, size, sha, None))
        if any(row["state"] != "verified" for row in entries):
            (archive,) = [r for r in manifest["files"] if r["name"].startswith("alexandria/")]
            entries.append(
                inspect(
                    output,
                    Path(archive["name"]).name,
                    archive["size"],
                    archive["sha256"],
                    archive["parts"],
                )
            )
    for record in manifest["files"]:
        group, name = record["name"].split("/", 1)
        if group == "alexandria":
            continue
        choice, folder = DESTINATIONS[group]
        if selection in ("all", choice):
            entries.append(
                inspect(
                    output,
                    str(Path(folder) / name),
                    record["size"],
                    record["sha256"],
                    record["parts"],
                )
            )
    if not entries or len({row["path"] for row in entries}) != len(entries):
        raise ValueError("Empty or duplicate installation targets")
    location = output
    while not location.exists():
        if location == location.parent:
            raise FileNotFoundError(location)
        location = location.parent
    available = shutil.disk_usage(location).free
    counts = Counter(row["state"] for row in entries)
    blocked = bool(counts["blocked"])
    additional = sum(row["size"] - row["reusable_bytes"] for row in entries)
    return dict(
        revision=manifest["revision"],
        selection=selection,
        installed=counts["verified"] == len(entries),
        counts=dict(sorted(counts.items())),
        available_bytes=available,
        additional_bytes=None if blocked else additional,
        space_shortfall_bytes=None if blocked else max(0, additional - available),
        source_bytes=None if blocked else sum(row["source_bytes"] for row in entries),
        source_parts=None if blocked else sum(row["source_parts"] for row in entries),
        files=entries,
    )

"""Recover the SPECTRA research database and checkpoint with Python's standard library.

The manifest fixes the size and SHA-256 of every part, finished file and
approved archive member. Run from either the code or the assets checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from http.client import IncompleteRead
import tarfile
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("asset_manifest.json")
REPOSITORY = "alovladi007/SPECTRA-Lab"
BLOCK = 1024 * 1024
DESTINATIONS = {
    "qwen-1.5b": ("model", "base-medium"),
    "qwen-0.5b": ("small", "base-small"),
    "indexes": ("indexes", ""),
    "studio": ("studio", ""),
}


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def complete(path, size, digest):
    if path.is_symlink():
        raise ValueError(f"Refusing symbolic link {path}")
    if not path.exists():
        return False
    if path.is_file() and path.stat().st_size == size and checksum(path) == digest:
        return True
    raise ValueError(f"Different file already exists. Move it aside first: {path}")


def path_under(root, name):
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe path {name}")
    return path


def source(root, commit, offline):
    """Prefer a local checkout, then a local Git object, then pinned HTTPS."""
    def fetch(name, size):
        path = path_under(root, name)
        if path.is_file():
            with path.open("rb") as stream:
                return stream.read(size + 1)
        if (root / ".git").exists():
            result = subprocess.run(
                ["git", "-C", str(root), "cat-file", "blob", f"{commit}:{name}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
            )
            if result.returncode == 0:
                return result.stdout
        if offline:
            raise FileNotFoundError(f"Offline part missing: {name}")
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{name}"
        for attempt in range(4):
            try:
                with urlopen(url, timeout=120) as response:
                    data = response.read(size + 1)
                if len(data) != size:
                    raise OSError(f"Incomplete transfer of {name}")
                return data
            except (OSError, IncompleteRead) as exc:
                if attempt == 3 or (isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)):
                    raise
                time.sleep(2 ** (attempt + 1))
    return fetch


def finish(tmp, dest, size, digest):
    if tmp.stat().st_size != size or checksum(tmp) != digest:
        raise ValueError(f"Final checksum mismatch for {dest}")
    # A link is atomic and cannot overwrite an existing destination.
    os.link(tmp, dest)
    tmp.unlink()


def checked_part(fetch, name, size, digest):
    data = fetch(name, size)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Bad part {name}. Rerun to retry.")
    return data


def audit_parts(manifest, selection, fetch):
    """Check every selected source part and concatenated file without installing it."""
    choices = {"alexandria": "database", **{g: v[0] for g, v in DESTINATIONS.items()}}
    seen = set()
    files = set()
    total = 0
    for record in manifest["files"]:
        group = record["name"].split("/", 1)[0]
        if group not in choices:
            raise ValueError(f"Unrecognized group {group}")
        if selection not in ("all", choices[group]):
            continue
        if record["name"] in files:
            raise ValueError(f"Repeated file {record['name']}")
        files.add(record["name"])
        digest = hashlib.sha256()
        length = 0
        for i, (name, size, expected) in enumerate(record["parts"], 1):
            if name in seen or not name.startswith(f"artifacts/{group}/"):
                raise ValueError(f"Unexpected part {name}")
            seen.add(name)
            digest.update(checked_part(fetch, name, size, expected))
            length += size
            if i % 10 == 0:
                print(f"{record['name']}  {i}/{len(record['parts'])}", flush=True)
        if not length or length != record["size"] or digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Final checksum mismatch for {record['name']}")
        total += length
        print(f"Verified source {record['name']} ({length} bytes)", flush=True)
    if not files:
        raise ValueError(f"No files for {selection}")
    print(f"Verified {len(files)} files, {len(seen)} parts, {total} bytes", flush=True)
    return len(files), len(seen), total


def assemble(record, dest, fetch):
    """Resume at the first incomplete or corrupt part. Publish only a verified file."""
    if complete(dest, record["size"], record["sha256"]):
        print(f"Verified {dest}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".spectra-partial")
    if tmp.is_symlink():
        raise ValueError(f"Refusing symbolic link {tmp}")
    with tmp.open("r+b" if tmp.exists() else "x+b") as stream:
        if os.fstat(stream.fileno()).st_nlink != 1:
            raise ValueError(f"Unexpected hard link {tmp}")
        for i, (name, size, digest) in enumerate(record["parts"], 1):
            offset = stream.tell()
            old = stream.read(size)
            if len(old) == size and hashlib.sha256(old).hexdigest() == digest:
                continue
            stream.seek(offset)
            stream.truncate()
            stream.write(checked_part(fetch, name, size, digest))
            stream.flush()
            print(f"{dest.name}  {i}/{len(record['parts'])}", flush=True)
        stream.truncate()
    finish(tmp, dest, record["size"], record["sha256"])


def unpack(archive, folder, members):
    """Copy only expected regular files. Ignore tar metadata and permissions."""
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tarfile.open(archive, "r|xz") as tar:
        for item in tar:
            if item.name not in members or not item.isfile() or item.name in seen:
                raise ValueError(f"Unexpected archive member {item.name}")
            size, digest = members[item.name]
            if size != item.size:
                raise ValueError(f"Bad size for {item.name}")
            dest = path_under(folder, item.name)
            seen.add(item.name)
            if complete(dest, size, digest):
                continue
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                tmp = Path(temp) / "member"
                with tar.extractfile(item) as src, tmp.open("xb") as out:
                    for block in iter(lambda: src.read(BLOCK), b""):
                        out.write(block)
                finish(tmp, dest, size, digest)
    if seen != set(members):
        raise ValueError("Incomplete database archive")


def restore(manifest, output, selection, fetch, check=False):
    if selection in ("all", "database"):
        folder = path_under(output, "pbe")
        members = manifest["database"]
        missing = [k for k, v in members.items() if not complete(path_under(folder, k), *v)]
        if missing:
            if check:
                raise FileNotFoundError(f"Missing database files {missing}")
            record, = [r for r in manifest["files"] if r["name"].startswith("alexandria/")]
            archive = path_under(output, Path(record["name"]).name)
            assemble(record, archive, fetch)
            unpack(archive, folder, members)
        print(f"Verified database files in {folder}", flush=True)
    for record in manifest["files"]:
        group, name = record["name"].split("/", 1)
        if group not in DESTINATIONS:
            continue
        choice, folder = DESTINATIONS[group]
        if selection not in ("all", choice):
            continue
        dest = path_under(output, str(Path(folder) / name))
        if check:
            if not complete(dest, record["size"], record["sha256"]):
                raise FileNotFoundError(dest)
        else:
            assemble(record, dest, fetch)
        print(f"Verified {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", nargs="?", choices=("all", "model", "small", "database", "indexes", "studio"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "data-local")
    parser.add_argument("--source", type=Path, default=ROOT, help="Root of the artifact checkout")
    parser.add_argument("--offline", action="store_true", help="Use only local parts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true",
        help="Inspect verified local files, reusable parts and space needed without installing",
    )
    mode.add_argument("--audit", action="store_true", help="Read and verify all selected source parts without installing")
    mode.add_argument("--check", action="store_true", help="Verify installed files without downloading")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_bytes())
    if manifest["version"] != 1:
        parser.error("Unrecognized manifest")
    fetch = source(args.source.resolve(), manifest["revision"], args.offline or args.check)
    try:
        if args.plan:
            from research.restore_plan import plan

            result = plan(manifest, args.output.resolve(), args.selection)
            print(json.dumps(result, indent=2))
            if "blocked" in result["counts"]:
                parser.exit(1, "Conflicting files. Choose a separate --output directory.\n")
        elif args.audit:
            audit_parts(manifest, args.selection, fetch)
        else:
            restore(manifest, args.output.resolve(), args.selection, fetch, args.check)
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"Restore failed: {exc}\n")


if __name__ == "__main__":
    main()

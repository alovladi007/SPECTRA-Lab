"""Verify or reassemble the frozen SPECTRA inputs from a local originals directory."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile


def check(ok, name):
    if not ok:
        raise ValueError(f"Archive mismatch or unsafe path: {name}")


def safe(root, name):
    path = root / name
    check(name and not Path(name).is_absolute() and ".." not in Path(name).parts, name)
    check(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), name)
    return path


def assemble(root, record, name, output):
    target = safe(output, name) if output else None
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            with target.open("rb") as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"], name)
    write = target and not target.exists()
    temp = NamedTemporaryFile(dir=target.parent) if write else nullcontext()
    with temp as dest:
        total = 0
        full = hashlib.sha256()
        parts = record["parts"]
        check(bool(parts), name)
        for i, (part, size, digest) in enumerate(parts):
            suffix = f".part{i:04d}" if len(parts) > 1 else ""
            check(part == "originals/files/" + name + suffix, part)
            source = safe(root, part.removeprefix("originals/"))
            check(source.stat().st_size == size, part)
            current = hashlib.sha256()
            with source.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    current.update(block)
                    full.update(block)
                    total += len(block)
                    if write:
                        dest.write(block)
            check(current.hexdigest() == digest, part)
        check(total == record["size"] and full.hexdigest() == record["sha256"], name)
        if write:
            dest.flush()
            target.hardlink_to(dest.name)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, help="Write verified originals to this directory")
    parser.add_argument("--group", help="Only process this top-level group, e.g. alexandria")
    args = parser.parse_args()
    root = args.source.resolve()
    sources = json.loads((root / "sources.json").read_bytes())
    inventory = json.loads((root / "inventory.json").read_bytes())
    check(set(sources) == set(inventory), "inventory")
    total = count = 0
    for name, spec in sorted(sources.items()):
        if args.group and name.split("/")[0] != args.group:
            continue
        record = inventory[name]
        check(record["sha256"] == spec["sha256"], name)
        total += assemble(root, record, name, args.output)
        count += 1
        print("Verified", name, record["size"])
    check(count, "empty selection")
    print(f"Verified {count} original files, {total} bytes")


if __name__ == "__main__":
    main()

"""Restore the two separately distributed benchmark inputs without ML dependencies."""

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "matbench_expt_gap.json.gz": (
        "https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz",
        "783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2",
    ),
    "dong.zip": (
        "https://raw.githubusercontent.com/QingyangDong-qd220/BandgapDatabase1/"
        "fc4046aea2d190253dcd32f1a38f469431bbac97/database.zip",
        "61bc781d99a0a33786fdbde5b6317a92dd49b34a431964b7d4a91f98e7a7607c",
    ),
}


def verify(path, name, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local regular file for {name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    if name.endswith(".gz"):
        with gzip.open(path) as stream:
            data = json.load(stream)
        if data["columns"] != ["composition", "gap expt"] or len(data["data"]) != 4604:
            raise ValueError("Unexpected Matbench release")
    else:
        with zipfile.ZipFile(path) as archive:
            if "database.csv" not in archive.namelist() or archive.testzip() is not None:
                raise ValueError("Unexpected literature database")
    print("Verified", name, path.stat().st_size, expected)


def restore(root, offline=False):
    if not offline:
        root.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in sorted(SOURCES.items()):
        target = root / name
        if offline or target.exists() or target.is_symlink():
            verify(target, name, expected)
            continue
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            temp = Path(scratch) / "download"
            request = urllib.request.Request(
                url, headers={"User-Agent": "SPECTRA-Lab/1.0 (+https://github.com/alovladi007/SPECTRA-Lab)"}
            )
            with urllib.request.urlopen(request, timeout=180) as source, temp.open("xb") as out:
                shutil.copyfileobj(source, out)
            verify(temp, name, expected)
            target.hardlink_to(temp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--offline", action="store_true", help="Check existing files only")
    args = parser.parse_args()
    restore(args.cache, args.offline)

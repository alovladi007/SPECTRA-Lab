"""Frozen upstream inputs. No executable objects or extracted paths."""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


from research.alexandria import digest, entries

ATLAS = Path(__file__).resolve().parents[1] / "services/analysis/app/research/atlas"
FIG = "https://ndownloader.figshare.com/files/"
SOURCES = {
    "bulk": (FIG + "64391379", "f9e0a3309f0000d5de1ec9e49c93963109ea45e63f451103f8f6595d2eabf7f5"),
    "3d": (FIG + "38521619", "d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6"),
    "2d": (FIG + "38521268", "eb38d5d16c15e8b9afeef964a47dd6434d2770fc601c21eab35b354ac2b06914"),
    "secom": (
        "https://archive.ics.uci.edu/static/public/179/secom.zip",
        "eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e",
    ),
}


def verified(root, key):
    path = root / (key + ".zip")
    if digest(path) != SOURCES[key][1]:
        raise ValueError(f"Source changed: {key}")
    return path


def structures(root, key):
    with zipfile.ZipFile(verified(root, key)) as z:
        (member,) = z.namelist()
        with z.open(member) as f:
            yield from entries(f, "[")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    root.mkdir(parents=True, exist_ok=True)
    for key, (url, sha) in SOURCES.items():
        path = root / (key + ".zip")
        if not path.exists():
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=180) as r, tmp.open("wb") as out:
                shutil.copyfileobj(r, out)
            if digest(tmp) != sha:
                raise ValueError(f"Source changed: {key}")
            tmp.replace(path)
        print(verified(root, key), sha)

"""Rebuild the split files from the exact SQLite release and verify their Git digests.

Invoke from the repository root with PYTHONPATH including services/analysis.
Use only an isolated temporary directory for the generated partitions.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.ml.rlhf.atlas_pairs import prepare
from app.ml.rlhf.contrast import build
from research.atlas_qa import audit
from research.restore_assets import MANIFEST, checksum
from research.sources import ATLAS


def main(database):
    release = json.loads(MANIFEST.read_bytes())
    records = {
        r["name"]: (r["size"], r["sha256"])
        for r in release["files"]
        if r["name"].startswith("indexes/")
    }
    for name, create in [("atlas-index", prepare), ("contrast-index", build)]:
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / name
            receipt = create(database, dest)
            for path in sorted(dest.iterdir()):
                key = "indexes/" + name + "/" + path.name
                if records.pop(key) != (path.stat().st_size, checksum(path)):
                    raise ValueError(f"Rebuilt file differs from the Git archive: {key}")
                print("Matched", key, flush=True)
            if name == "atlas-index":
                result = audit(database, dest)
                if json.loads(json.dumps(result)) != json.loads(
                    (ATLAS / "instructions.json").read_bytes()
                ):
                    raise ValueError("Independent SQL audit differs from the released results")
                print("Reconciled task membership, decisions and counts", flush=True)
            parts = receipt["partitions"]
            print(name, {k: v["n"] for k, v in parts.items()}, flush=True)
    if records:
        raise ValueError("Archived partitions missing from regeneration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    main(parser.parse_args().database)

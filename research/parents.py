"""Cache small sets of seed geometries for candidate relaxation."""

import argparse
import json
from pathlib import Path

from research.sources import ATLAS
from research.verify_pairs import extract


def run(root, n):
    parents = root / "parents"
    parents.mkdir(exist_ok=True)
    proposals = json.loads((ATLAS / "proposals.json").read_text())["shortlist"][:n]
    by_shard = {}
    for r in proposals:
        by_shard.setdefault(r["shard"], {})[r["parent"]] = r["ordinal"]
    for i, records in by_shard.items():
        extract((root, i, records, parents))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, default=12)
    args = p.parse_args()
    run(args.root, args.count)

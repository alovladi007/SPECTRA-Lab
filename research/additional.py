"""Separate independent calculations from publishing, for small-memory hosts."""

import argparse
import json
from pathlib import Path
from research.electronic import calculation, LEVELS
from research.sources import ATLAS


def extra(root, rank, level):
    rows = json.loads((ATLAS / "relax.json").read_text())
    row = rows[rank - 1]
    if row["rank"] != rank or not row["consistent"]:
        raise ValueError("Candidate did not pass two-start checks")
    root.mkdir(exist_ok=True, parents=True)
    for label, structure in [
        (row["formula"], row["nominal"]["structure"]),
        (row["parent"], row["initial"]),
    ]:
        v = calculation(root / (label + "-" + level), structure, level)
        print(
            label, level, v["iterations"], v["gap_eV"], v["direct_eV"], v["max_force"], flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--rank", type=int, default=5)
    p.add_argument("--level", choices=list(LEVELS), default="coarse")
    a = p.parse_args()
    extra(a.root, a.rank, a.level)

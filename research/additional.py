"""Separate independent calculations from publishing, for small-memory hosts."""

import argparse
import json
from pathlib import Path
from research.electronic import calculation, LEVELS
from research.sources import ATLAS


def extra(root, rank, level, merge=False):
    rows = json.loads((ATLAS / "relax.json").read_text())
    row = rows[rank - 1]
    if row["rank"] != rank or not row["consistent"]:
        raise ValueError("Candidate did not pass two-start checks")
    root.mkdir(exist_ok=True, parents=True)
    dst = ATLAS / "electronic.json"
    result = json.loads(dst.read_bytes()) if merge else {}
    for label, structure in [
        (row["formula"], row["nominal"]["structure"]),
        (row["parent"], row["initial"]),
    ]:
        v = calculation(root / (label + "-" + level), structure, level)
        result.setdefault(label, {})[level] = v
        print(
            label, level, v["iterations"], v["gap_eV"], v["direct_eV"], v["max_force"], flush=True
        )

    if merge:
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
        tmp.replace(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--rank", type=int, default=5)
    p.add_argument("--level", choices=list(LEVELS), default="coarse")
    p.add_argument("--merge", action="store_true")
    a = p.parse_args()
    extra(a.root, a.rank, a.level, a.merge)

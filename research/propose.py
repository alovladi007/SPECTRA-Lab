"""Generate single-species substitutions, then test recovery in withheld systems.

Novelty here is limited to absence of a reduced composition in two frozen indexes.
Scores come only from the PBE-trained ensemble. No relaxation is implied.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import torch

from research.alexandria import digest, signature
from research.composition import ATLAS, WIDTH, CrystalNet, encode, partition, predict
from research.hulls import counts

FAMILIES = [
    "Li Na K Rb Cs",
    "Mg Ca Sr Ba",
    "Al Ga In",
    "Si Ge Sn",
    "P Sb Bi",
    "S Se Te",
    "Cl Br I",
    "Cu Ag",
    "Ti Zr Hf",
    "Mo W",
    "Nb Ta",
    "Zn Mg",
]
ALLOWED = set("O N B C F Mn Fe Co Ni Y Sc".split()).union(*(set(g.split()) for g in FAMILIES))
SUB = {e: sorted({s for g in FAMILIES if e in g.split() for s in g.split()} - {e}) for e in ALLOWED}


def generate(parents):
    proposals = {}
    for mid, formula, system, sg, gap, direct, hull, _, shard, row, comp in parents:
        elements = system.split("-")
        if not (2 <= len(elements) <= 4 and set(elements) <= ALLOWED and partition(system) >= 2):
            continue
        if not (0.5 <= gap <= 3 and 0 <= direct - gap <= 0.05 + 1e-10):
            continue
        for e in elements:
            for sub in SUB[e]:
                if sub in elements:
                    continue
                c = counts(comp)
                c[sub] = c.pop(e)
                key = signature(c)
                identity = key, sg
                if identity in proposals:
                    proposals[identity]["parents"] += 1
                    continue
                proposals[identity] = dict(
                    composition=key,
                    formula="".join(a + str(c[a]) if c[a] != 1 else a for a in sorted(c)),
                    sg=sg,
                    system="-".join(sorted(c)),
                    substitution=[e, sub],
                    parent=mid,
                    parent_formula=formula,
                    parent_gap=gap,
                    shard=shard,
                    ordinal=row,
                    parents=1,
                )
    return list(proposals.values())


def infer(rows):
    data = torch.zeros((len(rows), WIDTH * 2 + 4), dtype=torch.long)
    for i, r in enumerate(rows):
        for j, (z, f) in enumerate(encode(r["composition"])):
            data[i, j] = z
            data[i, j + WIDTH] = f
        data[i, -4] = r["sg"]
    report = json.loads((ATLAS / "crystal.json").read_text())
    predictions = []
    for seed in report["seeds"]:
        path = ATLAS / f"crystal-{seed}.npz"
        assert digest(path) == report["weights"][str(seed)]
        with np.load(path, allow_pickle=False) as w:
            net = CrystalNet()
            net.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
        predictions.append(predict(net.eval(), data))
    return np.stack(predictions, axis=1)


def run(root):
    torch.set_num_threads(1)
    with gzip.open(ATLAS / "portable.json.gz") as f:
        parents = json.load(f)
    proposals = generate(parents)
    print("proposed", len(proposals), flush=True)
    signatures = {r["composition"] for r in json.loads((root / "hulls.json").read_text())}
    db = sqlite3.connect((root / "pbe/alexandria.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    forecasts = infer(proposals)
    confirmed = []
    absent = []
    for r, score in zip(proposals, forecasts):
        r["scores"] = [round(float(p), 6) for p in score[:, 2]]
        r["floor"] = min(r["scores"])
        hits = db.execute(
            "SELECT id,sg,gap,hull FROM material WHERE composition=?", (r["composition"],)
        ).fetchall()
        match = [h for h in hits if h[1] == r["sg"]]
        if not hits and r["composition"] not in signatures:
            absent.append(r)
        if len(match) == 1 and partition(r["system"]) == 0:
            mid, sg, gap, hull = match[0]
            confirmed.append(
                dict(**r, id=mid, gap=gap, hull=hull, passed=gap >= 0.5 and hull <= 0.05)
            )
    db.close()

    def order(a):
        return (-a["floor"], -a["parents"], a["composition"], a["sg"])

    confirmed.sort(key=order)
    absent.sort(key=order)
    k = len(confirmed) // 10
    if not k:
        raise ValueError("Insufficient blind recovery pairs")
    seen = set()
    shortlist = []
    for r in absent:
        if r["system"] in seen:
            continue
        shortlist.append(r)
        seen.add(r["system"])
        if len(shortlist) >= 150:
            break
    summary = dict(
        generated=len(proposals),
        missing=len(absent),
        missing_compositions=len({r["composition"] for r in absent}),
        blind=len(confirmed),
        positive=sum(r["passed"] for r in confirmed),
        top=k,
        hits=sum(r["passed"] for r in confirmed[:k]),
        shortlist=shortlist,
        examples=confirmed[:15],
    )
    print({k: v for k, v in summary.items() if isinstance(v, int)})
    (root / "proposals.json").write_text(json.dumps({"absent": absent, "blind": confirmed}))
    (ATLAS / "proposals.json").write_text(json.dumps(summary, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)

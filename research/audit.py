"""Paired release sensitivity analysis. Count JIDs, never infer experimental stability."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from research.alexandria import number, signature
from research.sources import ATLAS, SOURCES, structures


def val(record, key):
    v = record.get(key)
    return None if v in ("na", "", None) else number(v)


def fingerprint(a):
    subset = {k: a[k] for k in ["elements", "coords", "lattice_mat", "cartesian"]}
    return hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()


def project(a):
    atoms = a["atoms"]
    return dict(
        id=a["jid"],
        formula=a["formula"],
        composition=signature(Counter(atoms["elements"])),
        sg=int(a["spg_number"]),
        geometry=fingerprint(atoms),
        gap=val(a, "optb88vdw_bandgap"),
        mbj=val(a, "mbj_bandgap"),
        hull=val(a, "ehull"),
        formation=val(a, "formation_energy_peratom"),
    )


def compare(rows, threshold):
    old = sum(r["old_hull"] <= threshold for r in rows)
    new = sum(r["hull"] <= threshold for r in rows)
    kept = sum(max(r["old_hull"], r["hull"]) <= threshold for r in rows)
    return dict(
        threshold=threshold,
        paired=len(rows),
        prior=old,
        current=new,
        both=kept,
        dropped=old - kept,
        added=new - kept,
    )


def audit(root):
    old = {}
    for a in structures(root, "3d"):
        r = project(a)
        if r["id"] in old:
            raise ValueError("Repeated reference JID")
        old[r["id"]] = r
    seen = set()
    counts = Counter()
    pairs = []
    for a in structures(root, "bulk"):
        r = project(a)
        jid = r["id"]
        if jid in seen:
            raise ValueError("Repeated current JID")
        seen.add(jid)
        if jid not in old:
            counts["new_id"] += 1
            continue
        ref = old[jid]
        if ref["geometry"] != r["geometry"]:
            counts["geometry_changed"] += 1
            continue
        if r["gap"] is None or r["gap"] != ref["gap"]:
            counts["gap_missing_or_changed"] += 1
            continue
        if r["hull"] is None or ref["hull"] is None:
            counts["unpaired_hull"] += 1
            continue
        r["old_hull"] = ref["hull"]
        del r["geometry"]
        pairs.append(r)
    target = [r for r in pairs if 0.5 <= r["gap"] <= 3.0]
    confirmed = [r for r in target if r["mbj"] is not None and 0.5 <= r["mbj"] <= 3.0]
    summary = dict(
        reference=len(old),
        current=len(seen),
        retired=len(old.keys() - seen),
        reasons=dict(counts),
        all_pairs=compare(pairs, 0.05),
        screen=[compare(target, t) for t in (0.025, 0.05, 0.1, 0.2)],
        both_gaps=compare(confirmed, 0.05),
        unchanged_formation=sum(
            r["formation"] == old[r["id"]]["formation"] and r["formation"] is not None
            for r in target
        ),
        inputs={k: SOURCES[k] for k in ["3d", "bulk"]},
    )
    (root / "pairs.json").write_text(json.dumps(pairs, allow_nan=False))
    (ATLAS / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)

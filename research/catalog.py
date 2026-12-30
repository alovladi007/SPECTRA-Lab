"""Build the full population summary, a portable on-hull index and cross-source links."""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
from pathlib import Path

from research.alexandria import MANIFEST, digest
from research.sources import ATLAS


def count_direct_window(db):
    """Match the Studio and authenticated screen at the inclusive 50 meV boundary."""
    return db.execute(
        """SELECT count(*) FROM material NOT INDEXED WHERE hull BETWEEN 0 AND 0.05
           AND gap BETWEEN 0.5 AND 3 AND direct BETWEEN gap AND gap+0.05+1e-10"""
    ).fetchone()[0]


def export(root):
    db = sqlite3.connect((root / "pbe/alexandria.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    metadata = json.loads(MANIFEST.read_text())
    report = dict(shards=len(metadata), manifest_sha256=digest(MANIFEST))
    report["rows"], report["numeric_fields"], report["pbe_positive"], report["neg_hull"] = (
        db.execute(
            """
    SELECT count(*),count(gap)+count(direct)+count(hull)+count(formation)+count(volume),
           sum(gap>=0.5),sum(hull<0) FROM material
    """
        ).fetchone()
    )
    assert report["rows"] == sum(m["rows"] for m in metadata)
    report["composition_count"] = db.execute(
        "select count(*) from (select composition from material group by composition)"
    ).fetchone()[0]
    # Include every gapped entry with a reported zero energy above hull.
    lite = db.execute(
        """SELECT id,formula,system,sg,gap,direct,hull,formation,shard,ordinal,composition
                       FROM material WHERE hull=0 AND gap>=0.1 AND direct>=gap
                       ORDER BY gap,id"""
    ).fetchall()
    report["portable"] = len(lite)
    report["direct_window"] = count_direct_window(db)
    print(report, flush=True)
    payload = json.dumps(lite, allow_nan=False, separators=(",", ":")).encode()
    (ATLAS / "portable.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    (ATLAS / "population.json").write_text(json.dumps(report, indent=2) + "\n")
    db.close()


def crosswalk(root):
    db = sqlite3.connect((root / "pbe/alexandria.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    records = json.loads((root / "hulls.json").read_text())
    evidence = []
    for r in records:
        if r["mbj"] is None or r["gap"] is None or min(r["gap"], r["mbj"]) < 0.1:
            continue
        matches = db.execute(
            """SELECT id,formula,gap,direct,hull,sg,shard,ordinal FROM material
            WHERE composition=? AND sg=? ORDER BY id""",
            (r["composition"], r["sg"]),
        ).fetchall()
        if len(matches) != 1:
            continue
        mid, formula, gap, direct, hull, sg, shard, ordinal = matches[0]
        if None in (gap, direct, hull) or hull < 0:
            continue
        evidence.append(
            dict(
                id=mid,
                formula=formula,
                sg=sg,
                gap=gap,
                direct=direct,
                hull=hull,
                shard=shard,
                ordinal=ordinal,
                jid=r["id"],
                opt=r["gap"],
                mbj=r["mbj"],
                prior=r["old_hull"],
                current=r["hull"],
                reconstructed=r["above_formation"],
                mixture=r["mixture"],
                composition=r["composition"],
            )
        )
    # Avoid claiming unambiguous linkage if more than one JARVIS entry has the same key.
    from collections import Counter

    multiplicity = Counter((r["composition"], r["sg"]) for r in records)
    unique = [r for r in evidence if multiplicity[r["composition"], r["sg"]] == 1]
    (ATLAS / "links.json").write_text(
        json.dumps(unique, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(len(unique), "one-to-one composition + space group joins")
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    export(args.root)
    crosswalk(args.root)

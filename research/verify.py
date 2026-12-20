"""Verify the fixed research release without importing ML or database services."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
import sqlite3
from contextlib import closing
from pathlib import Path

from research.alexandria import MANIFEST, digest
from research.sources import ATLAS
from research.asset_checks import check_release
from research.experimental_checks import check_sem, check_patterns, check_sky

HOME = Path(__file__).resolve().parent
BASE = HOME.parent
CHECKS = HOME / "release.json"


def paths():
    return sorted(
        p
        for folder in [ATLAS, HOME / "models", HOME / "gf180", HOME / "secom"]
        for p in folder.rglob("*")
        if p.is_file() and not p.name.startswith(".") and "__pycache__" not in p.parts
    )


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def integrity(dbfile):
    with closing(
        sqlite3.connect(dbfile.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        check(db.execute("pragma integrity_check").fetchone() == ("ok",), "Invalid SQLite index")
        source = db.execute("SELECT shard,file,sha256,rows FROM source ORDER BY shard").fetchall()
        expected = json.loads(MANIFEST.read_text())
        check(
            source == [(i, r["file"], r["sha256"], r["rows"]) for i, r in enumerate(expected)],
            "Source manifest mismatch",
        )
        total = sum(r["rows"] for r in expected)
        check(
            db.execute("SELECT count(*) FROM material").fetchone()[0] == total, "Row count mismatch"
        )
        for mid, shard, ordinal in db.execute(
            "SELECT id,shard,ordinal FROM material WHERE rowid%100003=1"
        ):
            check(0 <= ordinal < expected[shard]["rows"], mid)
        print("Full index verified", total)


def verify(dbfile=None):
    manifest = json.loads(CHECKS.read_text())
    check_release(manifest["database_sha256"])
    expected = manifest["artifacts"]
    check(set(expected) == {str(f.relative_to(BASE)) for f in paths()}, "Artifact set differs")
    for file, sha in expected.items():
        check(digest(BASE / file) == sha, f"Changed file {file}")

    def data(key):
        return json.loads((ATLAS / f"{key}.json").read_bytes())

    population = data("population")
    check(digest(MANIFEST) == population["manifest_sha256"], "Source release mismatch")
    check(
        sum(r["rows"] for r in json.loads(MANIFEST.read_text())) == population["rows"],
        "Population mismatch",
    )
    with gzip.open(ATLAS / "portable.json.gz", "rt") as f:
        lite = json.load(f)
    check(
        len(lite) == population["portable"]
        and all(r[6] == 0 and r[5] >= r[4] >= 0.1 for r in lite),
        "Portable bounds",
    )
    links = data("links")
    check(
        len(links) == len({r["id"] for r in links}) == len({r["jid"] for r in links}),
        "Nonunique link",
    )
    geometry = data("geometry")
    check(set(geometry) == {r["id"] for r in links}, "Unmatched geometry IDs")
    check(
        all(abs(sum(w for _, w in r["mixture"]) - 1) < 1e-6 for r in links),
        "Unbalanced phase weights",
    )
    crystal = data("crystal")
    check(
        crystal["train"] + crystal["test"] + crystal["validation"] == population["rows"],
        "Model cohort",
    )
    for seed, sha in crystal["weights"].items():
        check(digest(ATLAS / f"crystal-{seed}.npz") == sha, "Ensemble mismatch")
    transfer = data("transfer")
    check(transfer["ensemble_sha256"] == digest(ATLAS / "ensemble.json"), "Transfer model changed")
    check(
        transfer["groups"] == sum(bool(x) for x in data("ensemble")["space_group_rows"]),
        "Symmetry support mismatch",
    )
    check(transfer["blind_sha256"] == digest(ATLAS / "blind.json"), "Ablation changed")
    blind = data("blind")["metrics"]
    check(
        all(blind[k] == crystal[k] for k in ("train", "validation", "test", "epochs", "seeds")),
        "Ablation cohorts",
    )
    for k, v in blind["weights"].items():
        check(v == digest(ATLAS / f"blind-{k}.npz"), "Ablation weights")
    check(
        len(data("reported")["catalog"]) == data("reported")["info"]["repeated"],
        "Literature reports",
    )
    for name, group in transfer["cohorts"].items():
        for method in ("empirical", "uniform", "blind"):
            v = group[method]
            check(
                v["tp"] + v["fn"] == v["positive"]
                and v["positive"] + v["tn"] + v["fp"] == v["n"]
                and 0 <= v["hits"] <= v["top"] <= v["n"]
                and 0 <= v["ap"] <= 1,
                f"Transfer table {name} {method}",
            )
    check(
        sum(transfer["cohorts"][k]["uniform"]["n"] for k in ("train", "validation", "test"))
        == transfer["rows"] - len(transfer["omitted"]),
        "Transfer total",
    )
    instructions = data("instructions")
    contrast = data("contrast")
    for release in [instructions, contrast]:
        check(
            release["database_sha256"] == manifest["database_sha256"], "Question evidence release"
        )
    for s in ("train", "test", "validation"):
        one = instructions["partitions"][s]
        two = contrast["partitions"][s]
        check(one["n"] == crystal[s] == sum(one["tasks"].values()), "Single-task partition")
        check(
            two["n"] + two["excluded"] == one["n"]
            and two["n"] == 2 * two["groups"]
            and two["examples"] == 3 * two["groups"]
            and sum(two["properties"].values()) == two["groups"],
            "Comparison partition",
        )
        base = 0
        for t, n in one["tasks"].items():
            counts = instructions["counts"][s][t]
            guess = instructions["majority"][t]
            tr = instructions["counts"]["train"][t]
            check(sum(counts.values()) == n and tr[guess] == max(tr.values()), "Majority rule")
            base += counts[guess]
        check(base == instructions["baseline_correct"][s], "Baseline count")
    c = contrast["control"]
    check(
        c["groups"] == contrast["partitions"]["test"]["groups"]
        and c["verified"] == c["n"] == 3 * c["groups"] == sum(x["n"] for x in c["fields"].values())
        and c["correct"] == sum(x["correct"] for x in c["fields"].values())
        and c["correct"] + sum(c["errors"].values()) == c["n"]
        and 0 <= c["complete"] <= c["groups"],
        "Paired controls",
    )
    from research.compare_units import parse

    for group in contrast["examples"]:
        check(
            len(group) == 3
            and all(parse(q) == q["response"] for q in group)
            and {json.loads(q["response"])["decision"] for q in group} == {"yes", "no", "unknown"},
            "Example pair mismatch",
        )
    if (ATLAS / "topics.json").exists():
        from research.topic_release import check_router, decisions

        check_router(data("topics"), data("title_router"))

        check(decisions(data("topics")) == data("topics")["decisions"], "Title results")
    from research.family_checks import check_families
    from research.feedback_checks import check_feedback
    from research.film_confirmation import check_confirmation
    from research.film_release import check_grid, check_process
    from research.overlay_checks import check_overlay
    from research.secom_release import check_daily

    check_families(dbfile)
    check_overlay()
    check_feedback()
    check_grid()
    check_process()
    check_confirmation()
    check_daily()
    from research.symmetry_checks import check_symmetry

    check_symmetry()
    check_sky()
    check_sem()
    check_patterns()
    powder = data("powder")
    refs = powder["reference"]
    audit = data("powder_validation")
    check(audit["reference_sha256"] == digest(ATLAS / "powder.json"), "Powder library changed")
    check(
        audit["pure"]["n"]
        == audit["mixed"]["n"]
        == len(refs)
        == len({v[0] for v in refs})
        == powder["rows"] - len(powder["excluded"]),
        "Powder count",
    )
    for name, agreement, p in refs:
        check(
            0.90 <= agreement <= 1
            and name not in powder["excluded"]
            and len(p) % 2 == 0
            and 6 <= len(p) <= 56
            and all(0 <= i <= 1700 and 0 < v <= 255 for i, v in zip(p[::2], p[1::2])),
            name,
        )
    short = data("proposals")["shortlist"]
    runs = data("relax")
    for i, r in enumerate(runs):
        check(
            r["rank"] == i + 1 and all(short[i][k] == r[k] for k in ["formula", "parent"]),
            "Wrong candidate",
        )
    passed = {r["formula"] for r in runs if r["consistent"]}
    check(passed == set(data("modes")) == set(data("boundary")), "Incomplete phonon checks")
    for name, steps in data("boundary").items():
        check(len(steps) == 2 and all(len(s["grid"]) == 8 for s in steps), name)
    for k, levels in data("electronic").items():
        for row in levels.values():
            check(
                len(row["edges_eV"]) == len(row["kpoints"])
                and row["direct_eV"] + 1e-5 >= row["gap_eV"],
                k,
            )
    trajectory = data("trajectory")
    check(trajectory["formula"] == runs[0]["formula"], "Ionic series mismatch")
    t = trajectory["steps"]
    check(
        t[0]["max_displacement"] < 1e-8
        and all(len(a["coords"]) == len(runs[0]["initial"]["species"]) for a in t),
        "Trajectory shape",
    )
    for step in t:
        check(
            step["converged"] == (step["max_force"] < trajectory["params"]["force_limit"]),
            "Ionic stopping status",
        )
    if "matched" in trajectory:
        from research.relaxed_gap import reconcile

        matched = trajectory["matched"]
        baseline = data("electronic")[trajectory["formula"]]["coarse"]
        check(
            reconcile(runs[0], trajectory, baseline, matched["final"]) == matched,
            "Inconsistent geometry comparison",
        )
    comp = data("competition")
    check(set(comp["reactions"]) == passed, "Missing candidate competition")
    by_name = {r["formula"]: r for r in runs}

    def atom_fractions(s):
        counts = Counter(s["species"])
        return {k: v / len(s["species"]) for k, v in counts.items()}

    audit = json.loads((HOME / "grid_review.json").read_text())
    check(
        comp["calculations"][audit["phase"]]["adjusted"]["input_sha256"]
        == audit["repeat"]["input_sha256"],
        "Unreviewed grid",
    )
    for terms in comp["calculations"].values():
        energies = [x["eV_per_atom"] for x in terms.values()]
        check(max(energies) - min(energies) < 2.0, "Extreme variation across PAW grids")
    for name, row in comp["reactions"].items():
        target = by_name[name]["nominal"]
        fractions = atom_fractions(target["structure"])
        for route in row["routes"]:
            mixture = Counter()
            average = 0.0
            for k, w in route["fractions"].items():
                phase = comp["phases"][k]
                check(0 < w <= 1 + 1e-9, "Invalid phase fraction")
                for el, v in atom_fractions(phase["initial"]).items():
                    mixture[el] += w * v
                average += w * phase["relaxed"]["energy_eV"]
            check(
                set(mixture) == set(fractions)
                and max(abs(mixture[e] - v) for e, v in fractions.items()) < 1e-7,
                "Unbalanced reference",
            )
            check(
                abs((target["energy_eV"] - average) * 1000 - route["margin_meV"]) < 1e-6,
                "Mixed reaction energy",
            )
            for level, delta in route.get("dft", {}).items():
                terms = comp["calculations"]
                value = terms[name][level]["eV_per_atom"] - sum(
                    w * terms[k][level]["eV_per_atom"] for k, w in route["fractions"].items()
                )
                check(abs(value * 1000 - delta) < 1e-6, "Inconsistent PAW margin")
    for card in data("evidence"):
        for key, sha in card["sources"].items():
            check(
                re.fullmatch("[a-z0-9_]+", key) and digest(ATLAS / f"{key}.json") == sha,
                "Stale evidence",
            )
    check(len(data("gap")) == 2, "Missing language adapter")
    paired = None
    for r in data("gap"):
        folder = HOME / "models" / r["base"].split("-")[1]
        for file, k in [
            ("adapter_model.safetensors", "adapter_sha256"),
            ("adapter_config.json", "config_sha256"),
            ("test.csv", "test_sha256"),
        ]:
            check(digest(folder / file) == r[k], f"Wrong {file}")
        with (folder / "test.csv").open() as f:
            rows = [(v["id"], v["system"], v["target"]) for v in csv.DictReader(f)]
        check(
            len(rows) == r["lora"]["n"]
            and all(
                int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 10 == 0 for _, s, _ in rows
            ),
            "Held-out partition mismatch",
        )
        check(paired is None or paired == rows, "Adapter test cohort mismatch")
        paired = rows
    check(
        digest(ATLAS / "publications.json") == data("latent")["publication_sha256"],
        "Literature changed",
    )
    with gzip.open(HOME / "gf180/comparisons.csv.gz", "rt") as f:
        check(sum(1 for _ in f) - 1 == data("devices")["summary"]["n"], "Regression cohort")
    print("Verified", len(expected), "research files")
    if dbfile:
        check(digest(dbfile) == manifest["database_sha256"], "Wrong database release")
        integrity(dbfile)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path)
    p.add_argument(
        "--record",
        action="store_true",
        help="Maintainers only. Replace the frozen release manifest.",
    )
    args = p.parse_args()
    if args.record:
        if not args.db:
            p.error("Recording requires the SQLite file")
        payload = {
            "database_sha256": digest(args.db),
            "artifacts": {str(f.relative_to(BASE)): digest(f) for f in paths()},
        }
        CHECKS.write_text(json.dumps(payload, indent=2) + "\n")
    verify(args.db)

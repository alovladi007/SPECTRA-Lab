"""Reconcile scan, source, formula-omission and edge results without ML packages."""

import base64
import gzip
import hashlib
import json
import math
from collections import Counter
from statistics import median
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
from research.alexandria import digest
from research.sources import ATLAS

HERE = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_sem():
    manifest = json.loads((HERE / "sem_sources.json").read_bytes())
    raw = json.loads((ATLAS / "sem.json").read_bytes())
    audit = json.loads((ATLAS / "sem_audit.json").read_bytes())
    check(audit["sha256"] == digest(ATLAS / "sem.json"), "SEM audit fingerprint")
    frames = {im["dose"]: im for im in raw["images"]}
    table = dict(raw["curve"])
    for im in raw["images"]:
        name = Path(urlsplit(im["url"]).path).name
        check(
            manifest[name]
            == im["sha256"]
            == hashlib.sha256(base64.b64decode(im["bmp"], validate=True)).hexdigest(),
            name,
        )
        check(im["bar"] == list(range(443, 594, 15)), "SEM scale")
    check(manifest[Path(urlsplit(raw["table"]).path).name] == raw["table_sha256"], "SEM table")
    expected = {
        (d, c, b) for d in [50, 60, 70, 80] for c in [0.35, 0.5, 0.65] for b in [1, 2, 4, 8]
    }
    for row in audit["rows"]:
        d = row["dose"]
        expected.remove((d, row["cut"], row["block"]))
        ref = frames[d]["checks"][[0.35, 0.5, 0.65].index(row["cut"])]
        check(
            math.isclose(ref["width"] * 1000 / 150, row["cd"], abs_tol=1e-7)
            and math.isclose(ref["pitch"] * 1000 / 150, row["pitch"], abs_tol=1e-7)
            and row["reported"] == table[d],
            "SEM independent profile",
        )
        check(
            row["n"] >= 12
            and row["n"] >= row["total"] * 0.8
            and row["withheld"] <= 1
            and row["trims"][0]["withheld"] == row["withheld"]
            and [r["trim"] for r in row["trims"]] == [0, 16, 40, 80, 128],
            "SEM pooling",
        )
    check(not expected, "Missing SEM settings")


def partition(formula):
    key = "".join(x for x in formula if not x.isdigit())
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 2


def check_patterns():
    data = json.loads((ATLAS / "measured.json").read_bytes())
    output = HERE / "opxrd_results.ndjson.gz"
    check(
        digest(output) == data["results_sha256"]
        and digest(ATLAS / "powder.json") == data["powder_sha256"],
        "Pattern provenance",
    )
    library = {file: key for file, key, _ in data["index"]}
    check(len(library) == len(data["index"]) == data["recomputed"], "Duplicate pattern source")
    with gzip.open(output, "rt") as stream:
        rows = list(map(json.loads, stream))
    independent = [r for r in rows if r["mode"] in {"external", "outside"}]
    check(
        len({r["source"] for r in independent}) == len(independent) == data["counts"]["accepted"]
        and len({r["formula"] for r in independent}) == data["formulas"],
        "Source pattern counts",
    )
    for mode, counts in data["summary"].items():
        cohort = [r for r in rows if r["mode"] == mode]
        check(
            len(cohort) == counts["n"] == len({r["source"] for r in cohort}), "Scored pattern count"
        )
        for r in cohort:
            check(
                0 <= r["score"] <= 1 and r["correct"] == (r["formula"] == r.get("winnerKey")),
                "Pattern score",
            )
            if mode in {"unseen", "outside"}:
                check(not r["correct"], "Omission leaked")
            if mode == "repeat":
                check(r["source"] != r["winner"], "Own pattern leaked")
            if mode in {"within", "unseen", "repeat"}:
                check(
                    r["formula"] == library[r["source"]] and r["winnerKey"] == library[r["winner"]],
                    "Pattern lookup",
                )
        check(
            sum(r["correct"] for r in cohort) == counts["top1"]
            and sum(r["score"] >= 0.8 and not r["correct"] for r in cohort) == counts["wrongAbove"],
            "Summary score",
        )
    for label, missing, available in [
        ("opxrd", "unseen", "within"),
        ("xbandgap", "outside", "external"),
    ]:
        info = data["calibration"][label]
        high = {}
        for row in rows:
            if row["mode"] == missing:
                key = row["formula"]
                high[key] = max(high.get(key, 0), row["score"])
        cal = sorted(x for k, x in high.items() if not partition(k))
        test = [x for k, x in high.items() if partition(k)]
        matched = [r for r in rows if r["mode"] == available and partition(r["formula"])]
        check(
            len(cal) == info["n"]
            and info["rank"] == math.ceil(0.95 * (len(cal) + 1))
            and cal[info["rank"] - 1] == info["threshold"],
            "Calibration cutoff",
        )
        for variant, t in [("baseline", 0.8), ("test", info["threshold"])]:
            check(
                info[variant]
                == dict(
                    falseAlarms=sum(x > t for x in test),
                    held=len(test),
                    positives=len(matched),
                    accepted=sum(r["score"] > t for r in matched),
                    correct=sum(r["score"] > t and r["correct"] for r in matched),
                ),
                "Calibration score",
            )


def check_sky():
    sky = json.loads((ATLAS / "sky.json").read_bytes())
    bundle = ATLAS / "sky130.zip"
    check(sky["sha256"] == digest(bundle), "SkyWater archive changed")
    samples = {row["id"]: row["files"] for row in sky["examples"]}
    names = {"AUTHORS", "LICENSE"}
    n = 0
    with zipfile.ZipFile(bundle) as archive:
        for i, row in enumerate(sky["pairs"]):
            name = row["path"]
            check(
                name.startswith("sky130_fd_pr/cells/")
                and ".." not in name
                and name.endswith(".mdm"),
                "Unexpected device file",
            )
            for j, key in enumerate([name, name.replace("IDVD", "IDVG")]):
                raw = archive.read(key)
                check(key not in names and hashlib.sha256(raw).hexdigest() == row["hashes"][j], key)
                names.add(key)
                n += raw.count(b"BEGIN_DB")
                if i in samples:
                    check(samples[i][j].encode("ascii") == raw, "Portable sample differs")
        check(
            len(names) == len(archive.namelist()) and set(archive.namelist()) == names,
            "Archive inventory",
        )
    check(
        n == sky["counts"]["blocks"]
        and sum(r["points"] for r in sky["pairs"]) == sky["counts"]["points"],
        "SKY130 block totals",
    )
    check(
        sum(r["crossings"] for r in sky["pairs"]) == sum(b["n"] for b in sky["bands"]),
        "Crossing count",
    )
    transfer = sky["transfer"]
    for k in ("n", "improved"):
        check(
            sum(v[k] for v in transfer["families"].values()) == transfer["overall"][k],
            "Transfer set",
        )

    transfer = json.loads((ATLAS / "sky_transfer.json").read_bytes())
    check(transfer["sky_sha256"] == digest(ATLAS / "sky.json"), "Cross-layout dataset mismatch")
    rows = transfer["records"]
    guard = json.loads((ATLAS / "sky_guard.json").read_bytes())
    check(
        guard["base"] == digest(ATLAS / "sky_transfer.json")
        and guard["script"] == digest(Path(__file__).with_name("sky_guard.py"))
        and set(guard["records"]) == {r["specimen"] for r in rows}
        and guard["draws"] == 2048,
        "Changed replay protocol",
    )
    for row in rows:
        votes, amplitude, cross, power, shift, change = guard["records"][row["specimen"]]
        check(
            0 <= votes <= guard["draws"]
            and type(votes) is int
            and power >= 0
            and amplitude >= 0
            and change > 0
            and math.isclose(amplitude**2, power * change**2, rel_tol=1e-9, abs_tol=1e-12)
            and math.isclose(cross - power, row["gain"], rel_tol=1e-9, abs_tol=1e-12)
            and math.isclose(shift - power, row["roll"], rel_tol=1e-9, abs_tol=1e-12),
            "Changed replay statistic",
        )
        if (row["calibration"] or 0) > 0 and row["gain"] <= -1:
            check(votes == guard["draws"], "Recheck the unanimous miss claim")
    identities = {int(row["specimen"]) for row in rows}
    check(
        len(identities) == len(rows)
        and min(identities) >= 0
        and max(identities) < len(sky["pairs"]),
        "Duplicate or unknown IC-CAP test row",
    )
    check(len(rows) + sum(transfer["excluded"].values()) == len(sky["pairs"]), "Lost IC-CAP cases")
    for row in rows:
        check(
            row["other_layouts"] >= 2
            and len(row["coefficients"]) == 2
            and all(math.isfinite(v) for v in row["coefficients"])
            and all(-math.inf < row[label] <= 1 for label in ("gain", "own", "roll")),
            "Invalid regression output",
        )
        check(
            row["family"] == sky["pairs"][int(row["specimen"])]["path"].split("/")[-2],
            "Incorrect family",
        )
    for name, rule in [
        ("all", lambda v: True),
        ("passes", lambda v: v is not None and v > 0),
        ("flagged", lambda v: v is None or v <= 0),
    ]:
        subset = [r for r in rows if rule(r["calibration"])]
        expected = transfer["diagnostic"][name]
        check(
            len(subset) == expected["n"]
            and sum(r["gain"] > 0 for r in subset) == expected["improved"]
            and sum(r["gain"] <= -1 for r in subset) == expected["severe"]
            and sum(r["zero_peak"] for r in subset) == expected["zero_peak"]
            and math.isclose(sum(1 / r["lags"] for r in subset), expected["expected_peak"])
            and math.isclose(max(1 - r["gain"] for r in subset), expected["worst_ratio"])
            and math.isclose(median(r["gain"] for r in subset), expected["median_gain"]),
            "Calibration check mismatch",
        )
    check(set(Counter(r["family"] for r in rows)) == set(transfer["families"]), "Missing family")
    for family, out in [("", transfer["overall"]), *transfer["families"].items()]:
        subset = [r for r in rows if not family or r["family"] == family]
        check(
            len(subset) == out["n"]
            and len({(r["family"], r["layout"]) for r in subset}) == out["layouts"]
            and sum(r["gain"] > 0 for r in subset) == out["improved"],
            "Layout counts",
        )
        for metric, field in [("gain", "gain"), ("own", "own"), ("control", "roll")]:
            check(
                math.isclose(out[metric], median(row[field] for row in subset), abs_tol=1e-12),
                "Layout median",
            )


if __name__ == "__main__":
    check_sky()
    check_sem()
    check_patterns()

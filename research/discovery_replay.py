"""Validate Discovery browser exports independently against the phase rows and weights."""

import argparse
import math
import re
from pathlib import Path

import numpy as np

from research.alexandria import signature
from research.discovery import MODEL, Record, deserialize, encode, fingerprint, predict, verify
from research.replay_numeric import check, compare, read_json


def energy_distance(row, target, method="graph"):
    # The browser rounds a non-negative quantity to the nearest nano-eV/atom.
    return math.floor(abs(row[method] - target / 1000) * 1e9 + 0.5), row["key"]


def integer(value, low, high):
    check(type(value) is int and low <= value <= high, "Invalid discovery control")


def decode(data, key):
    check(type(key) is str and 1 <= len(key) <= 80, "Missing composition")
    pairs = re.findall(r"([A-Z][a-z]?)([1-9][0-9]{0,2})", key)
    counts = {e: int(n) for e, n in pairs}
    check(
        1 <= len(counts) <= 7
        and sum(counts.values()) <= 96
        and set(counts) <= set(data["elements"])
        and signature(counts) == key,
        "Expected a supported, reduced composition",
    )
    return counts


def estimates(data, keys):
    elements = data["elements"]
    records = []
    for key in keys:
        counts = decode(data, key)
        records.append(Record(key, "-".join(counts), 0, "", 0.0, 0, 0, 0))
    ids, f, x, _ = encode(records, elements)
    members = predict(deserialize(data["networks"], len(elements)), ids, f, data["center"])
    linear = x @ data["ridge"]["weights"] + data["ridge"]["intercept"]
    out = []
    for i, key in enumerate(keys):
        species = []
        for e, n in decode(data, key).items():
            index = elements.index(e)
            fraction = float(x[i, index])
            _, lo, hi = data["support"][index]
            species.append(
                dict(
                    element=e,
                    index=index,
                    count=n,
                    fraction=fraction,
                    outside=fraction < lo or fraction > hi,
                )
            )
        out.append(
            dict(
                key=key,
                species=species,
                graph=float(members[i].mean()),
                ridge=float(linear[i]),
                members=members[i].tolist(),
            )
        )
    return out


def without_species(row):
    result = {k: v for k, v in row.items() if k != "species"}
    result["outside"] = [s["element"] for s in row["species"] if s["outside"]]
    return result


def identity(data):
    return {
        "modelSHA256": data["modelSHA256"],
        "inputs": data["inputs"],
        "credit": data["credit"],
        "target": data["target"],
        "units": "eV/atom unless marked meV/atom",
    }


def replay_virtual(packet, data):
    target = packet["targetMeV"]
    integer(target, -4500, 0)
    key, replace = packet["initial"]["key"], packet["replace"]
    counts = decode(data, key)
    check(type(replace) is str and replace in counts, "Invalid substitution species")
    replacements = [e for e in data["elements"] if e not in counts]
    number = counts.pop(replace)
    keys = [signature({**counts, e: number}) for e in replacements]
    ranking = packet["ranking"]
    broad = data.get("general")
    check(ranking == "graph" or (ranking == "general" and broad), "Invalid ranking model")
    all_rows = estimates(data, [key, *keys])
    if broad:
        cases = [
            Record(r["key"], "-".join(s["element"] for s in r["species"]), 0, "", 0.0, 0, 0, 0)
            for r in all_rows
        ]
        ids, f, _, _ = encode(cases, data["elements"])
        params = {k: np.asarray(v) for k, v in broad["network"]["parameters"].items()}
        scores = predict([params], ids, f, broad["center"])[:, 0]
    for i, r in enumerate(all_rows):
        r["general"] = float(scores[i]) if broad else None
        r["generalOutside"] = []
        if broad:
            for species in r["species"]:
                _, lo, hi = broad["support"][species["index"]]
                if not lo <= species["fraction"] <= hi:
                    r["generalOutside"].append(species["element"])
    first, *rows = all_rows
    alternatives = [
        dict(element=e, **without_species(row)) for e, row in zip(replacements, rows, strict=True)
    ]
    alternatives.sort(key=lambda r: energy_distance(r, target, ranking))
    return dict(
        schema="spectra.discovery-substitution.v1",
        **identity(data),
        scope=(
            "Hypothetical formula substitutions. Training overlap is possible. "
            "No calibrated coverage, site geometry, stability or synthesis claim."
        ),
        generalModelSHA256=broad["modelSHA256"] if broad else None,
        ranking=ranking,
        targetMeV=target,
        replace=replace,
        initial=first,
        alternatives=alternatives,
    )


def replay_search(packet, data):
    settings = packet["settings"]
    fields = {"targetMeV", "toleranceMeV", "budget", "arity", "level", "contains", "excludes"}
    check(isinstance(settings, dict) and settings.keys() == fields, "Invalid discovery settings")
    target, tolerance, budget = (settings[k] for k in ("targetMeV", "toleranceMeV", "budget"))
    arity, level = settings["arity"], settings["level"]
    required, forbidden = settings["contains"], settings["excludes"]
    integer(target, -4500, 0)
    integer(tolerance, 1, 500)
    integer(budget, 1, 100)
    integer(arity, 0, 7)
    integer(level, 80, 95)
    check(level in (80, 90, 95), "Invalid interval")
    check(
        all(e in ["", *data["elements"]] for e in (required, forbidden))
        and (not required or required != forbidden),
        "Invalid element filter",
    )
    interval = next(c for c in data["calibration"] if c["level"] == level)
    by_key = {}
    for key, identifier, formation, shard, ordinal, n, _ in data["test"]:
        species = decode(data, key)
        if (
            (arity and len(species) != arity)
            or (required and required not in species)
            or forbidden in species
        ):
            continue
        by_key[key] = dict(id=identifier, formation=formation, shard=shard, ordinal=ordinal, n=n)

    rows = estimates(data, list(by_key)) if by_key else []
    for row in rows:
        row.update(by_key[row["key"]])
    selected = packet["selected"]
    graph = sorted(rows, key=lambda r: energy_distance(r, target))[:budget]
    ridge = sorted(rows, key=lambda r: energy_distance(r, target, "ridge"))[:budget]
    check(selected in [r["key"] for r in graph] if graph else selected == "", "Invalid selection")

    def hits(group):
        return sum(abs(r["formation"] - target / 1000) <= tolerance / 1000 + 1e-12 for r in group)

    return dict(
        schema="spectra.discovery-search.v1",
        **identity(data),
        scope=(
            "Retrospective search on held-out systems from the 50 meV/atom near-direct "
            "multi-row cohort. Interval calibration uses whole systems before search."
        ),
        settings=settings,
        selected=selected,
        interval=interval,
        eligible=len(rows),
        available=hits(rows),
        hits=hits(graph),
        ridgeHits=hits(ridge),
        candidates=[
            dict(
                **without_species(row),
                lower=row["graph"] - interval["radius"],
                upper=row["graph"] + interval["radius"],
            )
            for row in graph
        ],
        ridgeOrder=[r["key"] for r in ridge],
    )


def replay_grid(data):
    rows = estimates(data, [r[0] for r in data["test"]])
    by_key = {r[0]: r[2] for r in data["test"]}
    windows = []
    for target in range(-4250, 0, 250):
        hits = {key for key, y in by_key.items() if abs(y - target / 1000) <= 0.05 + 1e-12}
        orders = {}
        for method in ("graph", "ridge"):
            ranked = sorted(rows, key=lambda r: energy_distance(r, target, method))
            orders[method] = [r["key"] for r in ranked[:20]]
        windows.append(
            dict(
                targetMeV=target,
                available=len(hits),
                hits=len(hits.intersection(orders["graph"])),
                ridgeHits=len(hits.intersection(orders["ridge"])),
                random=20 * len(hits) / len(by_key),
                graphOrder=orders["graph"],
                ridgeOrder=orders["ridge"],
            )
        )
    return dict(
        schema="spectra.discovery-grid.v1",
        **identity(data),
        scope=(
            "Fixed targets on one held-out pool. A formula may be selected for multiple targets. "
            "Random is the expectation for uniform draws without replacement."
        ),
        settings={"budget": 20, "toleranceMeV": 50},
        windows=windows,
        decisions=340,
        graphHits=sum(w["hits"] for w in windows),
        ridgeHits=sum(w["ridgeHits"] for w in windows),
        expectedHits=sum(w["random"] for w in windows),
    )


def replay(packet, data):
    check(isinstance(packet, dict), "Expected a discovery export")
    try:
        if packet["schema"] == "spectra.discovery-search.v1":
            expected = replay_search(packet, data)
        elif packet["schema"] == "spectra.discovery-substitution.v1":
            expected = replay_virtual(packet, data)
        elif packet["schema"] == "spectra.discovery-grid.v1":
            expected = replay_grid(data)
        elif packet["schema"] == data["schema"]:
            # Published weights, centering and support are copied verbatim in
            # this export. Numerical replay tolerances only apply to derived values.
            check(
                fingerprint(packet["networks"]) == data["modelSHA256"],
                "Screened network fingerprint mismatch",
            )
            if "general" in data:
                check(
                    fingerprint([packet["general"]["network"]]) == data["general"]["modelSHA256"],
                    "Broad network fingerprint mismatch",
                )
            check(packet == read_json(MODEL.read_bytes()), "Model package differs from release")
            expected = data
        else:
            raise ValueError("Unknown discovery schema")
        compare("discovery", packet, expected)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid discovery export") from exc
    return expected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    args = p.parse_args()
    atlas = verify(read_json(MODEL.read_bytes()))
    for report in args.reports:
        result = replay(read_json(report.read_bytes()), atlas)
        print(report, result["schema"], "verified")

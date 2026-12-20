"""Verify exported budget, tie bounds, selected observations and fitted log odds offline."""

import argparse
import json
import math
import re
from pathlib import Path

from research.replay_numeric import check, compare
from research.sources import ATLAS


def calculate(row, data):
    counts = [int(n) for n in re.findall(r"\d+", row["key"])]
    formation, gap, direct, hull = row["anchor"]
    system = next(i for i, end in enumerate([2, 15, 74, 142, 167, 194, 230]) if row["sg"] <= end)
    raw = [
        gap,
        min(gap - 0.5, 3 - gap),
        direct - gap,
        hull,
        formation,
        len(counts),
        math.log(sum(counts)),
        max(counts) / sum(counts),
        *[int(i == system) for i in range(6)],
    ]
    terms = []
    for v, name, center, scale, beta in zip(
        raw, data["variables"], data["center"], data["scale"], data["weights"][1:], strict=True
    ):
        terms.append(dict(name=name, raw=v, logOdds=float(beta * (v - center) / scale)))
    intercept = data["weights"][0]
    logit = intercept + math.fsum(t["logOdds"] for t in terms)
    score = 1 / (1 + math.exp(-max(-50, min(50, logit))))
    return dict(terms=terms, intercept=intercept, logit=logit, score=score)


def infer(row, data):
    prediction = calculate(row, data)
    check(abs(prediction["score"] - row["score"]) < 1e-11, "Released score mismatch")
    return prediction


def replay(packet):
    data = json.loads((ATLAS / "phase_triage.json").read_bytes())
    credit = json.loads((ATLAS / "phase_risk.json").read_bytes())["credit"]
    rows = data["ranking"]
    capacity = packet["result"]["capacity"]
    rank = packet["rank"]
    check(
        type(capacity) is int and type(rank) is int and 1 <= rank <= capacity <= len(rows),
        "Capacity or rank",
    )

    def top(column):
        ordered = sorted(rows, key=lambda row: (-row[column], row["key"]))
        threshold = ordered[capacity - 1][column]
        first = next(i for i, r in enumerate(ordered) if r[column] == threshold)
        last = next((i for i, r in enumerate(ordered) if r[column] < threshold), len(rows))
        ties = last - first
        slots = capacity - first
        fixed = sum(r["observed"] for r in ordered[:first])
        positives = sum(r["observed"] for r in ordered[first:last])
        boundary = dict(
            cutoff=threshold,
            tied=ties,
            slots=slots,
            positives=positives,
            low=fixed + max(0, positives - (ties - slots)),
            high=fixed + min(positives, slots),
            expected=fixed + slots * positives / ties,
        )
        return ordered[:capacity], boundary

    model, mb = top("score")
    prior, pb = top("prior")
    shared = {r["id"] for r in model} & {r["id"] for r in prior}
    total = sum(r["observed"] for r in rows)
    hits = sum(r["observed"] for r in model)
    result = dict(
        capacity=capacity,
        total=total,
        model=model,
        prior=prior,
        hits=hits,
        priorHits=sum(r["observed"] for r in prior),
        modelBoundary=mb,
        priorBoundary=pb,
        shared=len(shared),
        sharedHits=sum(r["observed"] for r in rows if r["id"] in shared),
        precision=hits / capacity,
        recall=hits / total,
        random=total * capacity / len(rows),
    )
    selected = model[rank - 1]
    expected = {
        k: data[k]
        for k in ["splits", "metrics", "intervals", "penalty", "validation", "deciles", "inputs"]
    }
    expected.update(
        schema="spectra.phase-triage.v1",
        credit=credit,
        task="Mixed outcomes at 50 meV/atom among unique passing minima with alternatives, near-direct PBE screen.",
        units="Anchor values are formation (eV/atom), fundamental and direct gaps (eV), hull (eV/atom). Witness values prepend the ID and space group.",
        order="Descending score or prior, then ascending reduced key.",
        result=result,
        rank=rank,
        selected=selected,
        calculation=infer(selected, data),
    )
    compare("review", packet, expected)
    return dict(capacity=capacity, hits=hits, rank=rank, selected=selected["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    print(replay(json.loads(parser.parse_args().packet.read_bytes())))

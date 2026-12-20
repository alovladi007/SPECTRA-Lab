"""Check symmetry study links, partition identity, labels and paired metrics."""

import base64
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from research.alexandria import digest
from research.sources import ATLAS


def check_symmetry():
    home = Path(__file__).parent
    archive = home / "models/symmetry/rank-fit.json.gz"
    fit = json.loads(gzip.decompress(archive.read_bytes()))
    model = json.loads((ATLAS / "symmetry.json").read_bytes())
    identity = model["identity"]
    best = fit["history"][fit["selected"]]
    if (
        digest(archive) != model["archive"]
        or fit["identity"] != identity
        or identity["network"] != digest(ATLAS / "ensemble.json")
        or identity["script"] != digest(home / "symmetry_rank.py")
        or best["beta"] != model["beta"]
        or len(model["beta"]) != 195
        or best["loss"] != min(h["loss"] for h in fit["history"])
        or model["penalty"] != best["penalty"]
        or len(fit["heads"]) != identity["draws"]
        or identity["draws"] != 256
        or b"".join(struct.pack("<195f", *head) for head in fit["heads"])
        != base64.b64decode(model["heads"], validate=True)
    ):
        raise ValueError("Symmetry fit changed")
    if model["train"] != fit["train"] or model["validation"] != fit["validation"]:
        raise ValueError("Symmetry cohort changed")
    test = model["test"]
    rows = [model[k]["rows"] for k in ("train", "validation", "test")]
    if rows != [4613129, 582466, 582319] or test["multi"] != test["tied"] + test["informative"]:
        raise ValueError("Unexpected split")
    totals = dict(ensemble=0.0, linear=0.0, uniform=0.0)
    wins = losses = disagree = alternatives = 0
    formulas = set()
    systems = set()
    for formula, candidates in model["cases"]:
        elements = re.findall("[A-Z][a-z]?", formula)
        system = "-".join(sorted(elements))
        systems.add(system)
        if (
            formula in formulas
            or int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10 != 0
        ):
            raise ValueError("Unexpected symmetry split")
        formulas.add(formula)
        groups = [r[0] for r in candidates]
        rates = [h / n for _, h, n, *_ in candidates]
        if (
            groups != sorted(set(groups))
            or groups[0] < 1
            or groups[-1] > 230
            or max(rates) == min(rates)
            or min(rates) < 0
            or max(rates) > 1
            or sum(c[5] for c in candidates) != identity["draws"]
            or any(
                not (0 <= p <= 1 and math.isfinite(s) and n > 0 and v >= 0)
                for _, _, n, p, s, v in candidates
            )
        ):
            raise ValueError("Invalid candidate list")
        base, head = [max(range(len(groups)), key=lambda j: candidates[j][k]) for k in (3, 4)]
        wins += rates[head] > rates[base]
        losses += rates[head] < rates[base]
        disagree += base != head
        totals["ensemble"] += rates[base]
        totals["linear"] += rates[head]
        totals["uniform"] += sum(rates) / len(rates)
        alternatives += len(groups)
    counts = dict(
        wins=wins,
        losses=losses,
        disagree=disagree,
        alternatives=alternatives,
        informative=len(formulas),
        systems=len(systems),
    )
    if any(test[k] != v for k, v in counts.items()):
        raise ValueError("Inconsistent symmetry counts")
    for method, total in totals.items():
        if not math.isclose(total / len(formulas), test[method]["conditional"]) or not math.isclose(
            (total + test["constant_sum"]) / test["multi"], test[method]["overall"]
        ):
            raise ValueError("Choice means changed")

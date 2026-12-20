"""Validate a Studio cohort download against the pinned transfer study."""

import argparse
import json
from pathlib import Path

from research.alexandria import digest
from research.sources import ATLAS

SOURCE = ATLAS / "phase_transfer.json"
SHA = "9a0c38b78cb15ccb21240a25de7302b4e2bea0044836d727c95ac0783ac195ab"
UNITS = "meV/atom. Estimates give mean, lower and upper 95% cluster bootstrap limits."


def replay(packet):
    if digest(SOURCE) != SHA:
        raise ValueError("Unexpected reference study")
    data = json.loads(SOURCE.read_bytes())
    selection = packet["selection"]
    if set(selection) != {"window", "cohort", "method"}:
        raise ValueError("Invalid controls")
    w, cohort, method = (selection[k] for k in ("window", "cohort", "method"))
    if type(w) is not int or cohort not in ("all", "common", "new"):
        raise ValueError("Invalid cohort or window")
    if type(method) is not int or not 0 <= method < len(data["methods"]):
        raise ValueError("Invalid weights")
    cell = next((c for c in data["cells"] if c["window"] == w), None)
    if not cell or not cell[cohort]:
        raise ValueError("Unavailable selection")
    expected = dict(
        schema="spectra.phase-transfer.v1", selection=selection, units=UNITS, study=data
    )

    # JavaScript serializes integral floating point values as integers.
    def compare(a, b):
        if isinstance(b, dict):
            return (
                isinstance(a, dict) and a.keys() == b.keys() and all(compare(a[k], b[k]) for k in b)
            )
        if isinstance(b, list):
            return (
                isinstance(a, list)
                and len(a) == len(b)
                and all(compare(x, y) for x, y in zip(a, b))
            )
        if isinstance(b, float):
            return type(a) in (int, float) and a == b
        return type(a) is type(b) and a == b

    if not compare(packet, expected):
        raise ValueError("Evidence differs from the published study")
    group = cell[cohort]
    return dict(
        **selection,
        n=group["model"]["n"],
        conflicts=group["model"]["positive"],
        gain=group["gain"],
        failureWeight=group["mixtures"][method],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    print(json.dumps(replay(json.loads(parser.parse_args().export.read_bytes()))))

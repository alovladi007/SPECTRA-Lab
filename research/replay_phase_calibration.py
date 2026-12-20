"""Validate a Studio calibration CSV without a model runtime or database."""

import argparse
import csv
import io
import json
from pathlib import Path

from research.alexandria import digest
from research.replay_numeric import check
from research.replay_phase_transfer import SHA, reference
from research.sources import ATLAS

SOURCE = ATLAS / "phase_calibration.json"
CALIBRATION = "59892b97d0b70bb6e9d8890899f6d9889bbf7bbf855e3f1458b57ddea5ee49ec"
HEADER = """window_meV_atom predictor selected train_n train_conflicts test_n test_conflicts
element_sets log_odds_offset frozen_mean adjusted_mean frozen_brier adjusted_brier
frozen_log_loss adjusted_log_loss anchor_gain_vs_frozen frozen_lo95 frozen_hi95
anchor_gain_vs_adjusted_sg sg_lo95 sg_hi95 training_roster_sha256 test_roster_sha256
database_sha256 model_sha256 transfer_sha256 source_credit""".split()


def replay(text):
    study = reference()
    check(digest(SOURCE) == CALIBRATION, "Changed calibration release")
    fit = json.loads(SOURCE.read_bytes())
    check(fit["transfer"] == SHA and study["credit"] == fit["credit"], "Release mismatch")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    check(next(reader, None) == HEADER, "Calibration CSV columns")
    selected = []
    for cell, source in zip(fit["cells"], study["cells"], strict=True):
        group = source["all"]
        train = cell["training"]
        for name in ("model", "spaceGroup", "constant"):
            row = next(reader, [])
            check(len(row) == len(HEADER) and row[2] in ("0", "1"), "Row shape or selection")
            m, b = cell["adjusted"][name], group[name]
            if row[2] == "1":
                selected.append(dict(window=cell["window"], predictor=name, adjusted=m))
            gains = (
                [*cell["versusFrozen"], *cell["versusSpaceGroup"]] if name == "model" else [""] * 6
            )
            expected = [
                cell["window"],
                name,
                row[2],
                train["n"],
                train["positive"],
                b["n"],
                b["positive"],
                group["systems"],
                m["offset"],
                b["mean"],
                m["mean"],
                b["brier"],
                m["brier"],
                b["logLoss"],
                m["logLoss"],
                *gains,
                train["roster"],
                group["roster"],
                study["database"],
                study["modelHash"],
                SHA,
                study["credit"],
            ]
            for field, raw, value in zip(HEADER, row, expected, strict=True):
                check(
                    float(raw) == value if type(value) is float else raw == str(value),
                    f"Calibration mismatch at {cell['window']} {name} {field}",
                )
    check(next(reader, None) is None and len(selected) == 1, "Unexpected rows or selection")
    return selected[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    print(json.dumps(replay(parser.parse_args().export.read_text(encoding="utf-8"))))

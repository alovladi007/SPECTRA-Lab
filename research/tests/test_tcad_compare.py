"""Arithmetic controls for the independent C–V export verifier."""

import itertools
import math
from copy import deepcopy
from unittest.mock import patch

import pytest

from research.tcad_compare import CONDITIONS, LIMITATIONS, METHOD, reconstruct, replay


def control():
    # Simple linear curve only for checking bookkeeping and unit conversions.
    return {
        "caution": 0.1,
        "sweep": {
            "rows": [
                {"gateV": x, "cap_F_m2": (x + 2) / 1000, "occupancy": 0.2 if x == 1 else 0.01}
                for x in (-1.0, 0.0, 1.0)
            ]
        },
    }


def test_units_brackets_repeats_and_return_sweep():
    text = "gate_mV,cap_pF\r\n-2000,5\r\n-500,3\r\n-500,7\r\n500,5\r\n500,1\r\n0,0\r\n-500,-2\r\n"
    result = reconstruct(text, 2000, control())
    ascent, descent = result["sweeps"]
    assert ascent["outsideRows"] == 1 and ascent["matchedRows"] == 3
    assert ascent["repeatedRows"] == 2 and ascent["cautionRows"] == 1
    assert ascent["rows"][0]["estimate"] is None
    assert ascent["rows"][1]["estimate"]["bracket_V"] == [-1, 0]
    assert ascent["rows"][2]["residual_F_m2"] == pytest.approx(0.002)
    assert ascent["stats"] == pytest.approx(
        dict(
            distinctBiases=2,
            mean_F_m2=0.0005,
            mae_F_m2=0.0005,
            rmse_F_m2=0.001 / math.sqrt(2),
            maxAbs_F_m2=0.001,
        )
    )
    assert descent["direction"] == "reverse" and descent["nonpositiveRows"] == 2
    assert descent["rows"][0]["line"] == 6
    assert descent["rows"][1]["estimate"]["bracket_V"] == [0, 0]
    assert descent["stats"]["mean_F_m2"] == pytest.approx((-0.002 - 0.002 - 0.0025) / 3)


def test_reversals_and_repeats_keep_each_record_exactly_once():
    for biases in itertools.product((-1, 0, 1), repeat=7):
        csv = "gate_V,cap_F_m2\n" + "".join(f"{v},0.001\n" for v in biases)
        passes = reconstruct(csv, None, control())["sweeps"]
        assert [r["line"] for p in passes for r in p["rows"]] == list(range(2, 9))
        for p in passes:
            values = [r["gateV"] for r in p["rows"]]
            assert values == sorted(values, reverse=p["direction"] == "reverse")


@pytest.mark.parametrize(
    "data",
    [
        "gate_V,cap_pF\n0,1",
        "gate_V,cap_F_m2\n0,NaN",
        "gate_V,cap_F_m2\n0,1e-400",
        "gate_V,cap_F_m2,sweep\n0,1,forward\n-1,3,forward",
        "gate_mV,cap_F_m2\n1e-322,1",
        "gate_V,cap_F_m2\n1,1\n\n",
        "gate_V,cap_F_m2\n",
        "gate_V,cap_F_m2\n" + "0,1\n1,1\n" * 70,
    ],
)
def test_invalid_inputs(data):
    with pytest.raises(ValueError):
        reconstruct(data, None, control())


def test_independently_supplied_file_area_and_changed_export():
    csv = "gate_V,cap_nF,sweep\n0,0.02,forward\n1,0.02,forward\n"
    example = {
        "schema": "spectra.mos-comparison.v1",
        "simulation": control(),
        "method": METHOD,
        "limitations": LIMITATIONS,
        "input": {
            "csv": csv,
            "filename": "unused.csv",
            "origin": "local CSV file",
            "declaredConditions": CONDITIONS,
        },
        "comparison": reconstruct(csv, 10000, control()),
    }
    # The Playwright test also exercises the full independent SI replay.
    with patch("research.tcad_compare.replay_simulation") as solver:
        assert replay(example, original=csv.encode(), area_um2=10000) == example["comparison"]
        solver.assert_called_once_with(example["simulation"])
        with pytest.raises(ValueError, match="CSV mismatch"):
            replay(example, original=b"changed")
        with pytest.raises(ValueError, match="area mismatch"):
            replay(example, area_um2=100)
        for path in [
            ("units", "factorTo_F_m2"),
            ("sweeps", 0, "stats", "rmse_F_m2"),
            ("sweeps", 0, "rows", 0, "repeats"),
            ("sweeps", 0, "rows", 0, "residual_F_m2"),
            ("sweeps", 0, "rows", 1, "estimate", "caution"),
            ("sweeps", 0, "direction"),
        ]:
            changed = deepcopy(example)
            field = changed["comparison"]
            for key in path[:-1]:
                field = field[key]
            field[path[-1]] = 99
            with pytest.raises(ValueError):
                replay(changed)

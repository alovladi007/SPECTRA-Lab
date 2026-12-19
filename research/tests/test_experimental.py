"""Exercise the experimental-data exclusion rules without external access."""

import json
import numpy as np
import pytest

from research.opxrd import process
from research.reported_gaps import plain


def document():
    x = np.linspace(10, 80, 1401)
    a = json.dumps({"symbol": "Ga3+", "occupancy": 1})
    b = json.dumps({"symbol": "N3-", "occupancy": 1})
    ph = json.dumps({"basis": json.dumps([a, b, a, b])})
    return dict(
        label=dict(
            phases=[ph], is_simulated=False, xray_info=json.dumps({"primary_wavelength": "1.5406"})
        ),
        two_theta_values=x.tolist(),
        intensities=(np.sin(x) * 20 + 21).tolist(),
    )


def screen(doc):
    return process(doc, "source0", {"Ga", "N"})


def test_label_and_angular_support():
    d = document()
    result = screen(d)
    assert result["key"] == "Ga1N1"
    assert result["start"] == 100 and len(result["values"]) == 1401
    assert max(result["values"]) == 65535
    d["label"]["phases"] *= 2
    assert screen(d) == "other_phase_count"


def test_sampling_and_wavelength():
    d = document()
    d["label"]["xray_info"] = {"primary_wavelength": 1.23}
    assert screen(d) == "other_wavelength"
    d = document()
    d["two_theta_values"][0] = d["two_theta_values"][1]
    assert screen(d) == "sampling"
    d = document()
    d["intensities"][1] = float("nan")
    assert screen(d) == "malformed"


@pytest.mark.parametrize("tag", [None, True, "False", 0])
def test_requires_explicit_experimental_flag(tag):
    d = document()
    d["label"]["is_simulated"] = tag
    assert screen(d) == "simulated_or_unknown"


def test_ambiguous_or_variable_formulae():
    allowed = {"Ga", "N", "O", "Al"}
    assert plain("Al2O3", allowed) == {"Al": 2, "O": 3}
    for label in ["N", "Ga1-xAlxN", "Al0.5Ga0.5N", "GaN:O", "GaN/GaN", "GaNGa", "Ga00N", "QqN"]:
        assert plain(label, allowed) is None

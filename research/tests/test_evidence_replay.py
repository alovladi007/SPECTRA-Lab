"""Adversarial cases for the split-by-split evidence checks."""

from copy import deepcopy
import json

import pytest

from research.sources import ATLAS
from research.tests.check_individual_replay import read
from research.evidence_checks import REFERENCE, check_results, match, reconcile
from services.analysis.app.ml.rlhf.atlas_pairs import example, task_for


def prompt(task, gap=0.5, direct=0.5, hull=0.05):
    i = next(i for i in range(3000) if task_for(0, i) == task and i % 4 == 2)
    return example(("agm1", "Al", "Al", 1, gap, direct, hull, 0, i))["prompt"]


@pytest.mark.parametrize(
    "task,values,decision",
    [
        ("gap_order", dict(), "yes"),
        ("gap_order", dict(direct=0.499999), "no"),
        ("gap_order", dict(direct=None), "unknown"),
        ("hull_limit", dict(), "yes"),
        ("hull_limit", dict(hull=0.050001), "no"),
        ("hull_limit", dict(hull=None), "unknown"),
        ("joint_screen", dict(), "yes"),
        ("joint_screen", dict(gap=0.0), "no"),
        ("joint_screen", dict(hull=-0.000001), "yes"),
        ("joint_screen", dict(gap=None), "unknown"),
    ],
)
def test_prompt_only_control(task, values, decision):
    assert read(prompt(task, **values)) == (task, "agm1", decision)


def test_unrecognized_threshold():
    with pytest.raises(ValueError, match="Unknown evidence"):
        read(prompt("hull_limit").replace("50 meV", "51 meV"))


def test_test_signature_and_counts():
    release = json.loads((ATLAS / "contrast.json").read_bytes())
    reference = release["control"]
    reconcile(reference, release)
    for key in ("masked_correct", "verified", "groups", "n", "complete", "correct"):
        with pytest.raises(ValueError):
            reconcile(dict(reference, **{key: reference[key] - 1}), release)
    with pytest.raises(ValueError, match="order"):
        reconcile(dict(reference, prompt_sha256="0" * 64), release)
    incorrect = deepcopy(reference)
    incorrect["fields"]["energy above hull"]["n"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        reconcile(incorrect, release)


def test_all_prompt_signatures_and_control_totals():
    data = json.loads(REFERENCE.read_bytes())
    one = json.loads((ATLAS / "instructions.json").read_bytes())
    paired = json.loads((ATLAS / "contrast.json").read_bytes())
    check_results(data, one, paired)
    for kind in ("individual", "paired"):
        for result in data[kind].values():
            match(kind, result)
            with pytest.raises(ValueError, match="Different"):
                match(kind, dict(result, prompt_sha256="f" * 64))
    assert sum(r["verified"] for r in data["individual"].values()) == 5777914
    assert sum(r["verified"] for r in data["paired"].values()) == 8666868
    for key in ("verified", "baseline_correct"):
        broken = deepcopy(data)
        broken["individual"]["train"][key] -= 1
        with pytest.raises(ValueError, match="individual"):
            check_results(broken, one, paired)
    duplicate = deepcopy(data)
    duplicate["paired"]["train"]["prompt_sha256"] = data["individual"]["test"]["prompt_sha256"]
    with pytest.raises(ValueError, match="fingerprint"):
        check_results(duplicate, one, paired)
    del data["paired"]["validation"]
    with pytest.raises(ValueError, match="Incomplete"):
        check_results(data, one, paired)

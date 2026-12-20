"""Reject damaged scores, identifiers, order, labels and source locations."""

import json
import pytest

from research.screening_cohort import check, OUT


def test_published_predictions():
    check(json.loads(OUT.read_bytes()))


@pytest.mark.parametrize(
    "problem", ["swap", "score", "system", "label", "order", "ordinal", "method", "missing"]
)
def test_reject_damaged_replay(problem):
    data = json.loads(OUT.read_bytes())
    a, b = data["rows"][:2]
    if problem == "swap":
        data["rows"][:2] = [b, a]
    elif problem == "score":
        a["scores"][3] += 0.001
    elif problem == "system":
        a["system"] = "As"
    elif problem == "label":
        a["gap"] = 0.5
    elif problem == "order":
        a["scores"].reverse()
    elif problem == "ordinal":
        a["ordinal"] = b["ordinal"]
    elif problem == "method":
        data["methods"].reverse()
    else:
        data["rows"].pop()
    with pytest.raises(ValueError):
        check(data)

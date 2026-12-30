"""Independent rank, tie, calibration and resume tests using deterministic test vectors."""

from itertools import combinations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score
from research.lm_transfer_report import Ranking, fit, intervals, parse, select, summarize


def test_exhaustive_tie_policy():
    y = np.array([1, 0, 1, 1, 1, 0, 0, 0, 0, 0])
    score = np.array([2, 2, 2, 2, 3, 1, 1, 1, 1, 0])
    ap, reviews = Ranking(y, score).evaluate(np.ones(10, dtype=int), [10, 30, 50, 100])
    assert ap == pytest.approx(average_precision_score(y, score))
    assert reviews["10"]["precision"] == 1.0
    # Average over all possible choices at the boundary.
    possibilities = [(1 + sum(y[i] for i in chosen)) / 3 for chosen in combinations(range(4), 2)]
    assert reviews["30"]["precision"] == pytest.approx(np.mean(possibilities))
    assert reviews["50"]["recall"] == reviews["100"]["recall"] == 1.0
    assert reviews["100"]["precision"] == 0.4


def test_weighted_ap_and_pairing():
    rng = np.random.default_rng(617)
    y = rng.integers(2, size=300)
    s = rng.integers(20, size=300)
    w = rng.integers(3, size=300)
    rank = Ranking(y, s)
    ap, _ = rank.evaluate(w)
    assert ap == pytest.approx(average_precision_score(y, s, sample_weight=w))
    ci = intervals(y, [rank] * 4, 100)
    for comparison in ci["comparisons"].values():
        assert comparison == {"ap": [0.0, 0.0], "precision10": [0.0, 0.0]}


def test_no_outcome_leakage_in_calibration():
    rng = np.random.default_rng(91)
    x = rng.normal(size=(420, 3))
    y = rng.integers(2, size=420)
    score, p, config = fit(y[:200], x[:200], x[200:])
    changed = y.copy()
    changed[200:] = 1 - changed[200:]
    alternate = summarize(changed, x, split=200, repeats=10)
    assert np.allclose(x[200:].T, score[:3])
    assert ((p > 0) & (p < 1)).all()
    for key, values in alternate["models"].items():
        assert values["calibration"] == config[key]
        assert sum(b["n"] for b in values["reliability"]) == 220


def test_incomplete_result(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("id,formula\n")
    with pytest.raises(ValueError, match="test count"):
        select(path, 900)
    with pytest.raises(ValueError, match="Incomplete"):
        select(path, 2048)
    with pytest.raises(ValueError, match="Wrong score columns"):
        parse(path.read_bytes())

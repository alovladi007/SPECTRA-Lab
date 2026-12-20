"""Small independent tests for the ranking objective and candidate populations."""

import json
import numpy as np
import pytest
from scipy.optimize import check_grad

from research.symmetry_rank import Cohort, NETWORK, partition
from research.symmetry_release import choices


def fixtures():
    rows = []
    for z, sg, gap, hull in [
        (14, 227, 1, 1),
        (14, 227, 1, 0),
        (14, 186, 1, 1),
        (14, 1, 0, 0),
        (32, 227, 0, 1),
        (32, 186, 0, 1),
        (6, 2, 1, 1),
        (6, 1, 0, 0),
        (6, 1, 0, 0),
        (8, 5, 1, 0),
    ]:
        row = np.zeros(28, dtype=np.int16)
        row[0], row[12] = z, 1
        row[24:] = [sg, 2, gap, hull]
        rows.append(row)
    return np.stack(rows)


def test_equal_formulas_and_counts():
    data = fixtures()
    report, groups, counts, hits, sizes = partition(data, 2)
    assert report["ambiguous"] == 1
    assert report["multi"] == 3 and report["informative"] == 2
    assert counts.tolist() == [2, 3] and report["tied"] == 1
    assert groups[:, 24].tolist() == [1, 2, 1, 186, 227]
    assert (hits / sizes).tolist() == [0.0, 1.0, 0.0, 1.0, 0.5]
    again = partition(data[::-1], 2)
    for a, b in zip(again[1:], (groups, counts, hits, sizes)):
        assert np.array_equal(a, b)


def test_pairwise_loss_gradient_and_resampling():
    sample = Cohort(fixtures(), [2], json.loads(NETWORK.read_bytes()))
    w = sample.weights()
    assert np.bincount(sample.origin, weights=w) == pytest.approx([0.5, 0.5])
    assert sample.weights(31).sum() == pytest.approx(1)
    assert (sample.rates[sample.better] > sample.rates[sample.worse]).all()
    assert sample.loss(sample.rates, w) < sample.loss(-sample.rates, w)
    assert choices(sample, sample.rates).tolist() == [1, 3]
    assert choices(sample, np.ones_like(sample.rates)).tolist() == [0, 2]
    rng = np.random.default_rng(815)
    beta = rng.normal(size=sample.x.shape[1]) * 0.02

    def fn(x):
        return sample.objective(x, w, 0.01)

    assert check_grad(lambda x: fn(x)[0], lambda x: fn(x)[1], beta) < 5e-5

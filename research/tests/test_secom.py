"""Causality boundary, date resampling, ranks and archive identity."""

import numpy as np
import pytest

from research.secom_release import ROOT, calendar
from research.secom_stability import daily_ranks, refit, sample_days
from research.yield_study import blocks, load


def test_groups_and_ties():
    days = np.array([1, 1, 1, 2, 2])
    labels = np.array([1, 1, 0, 0, 0])
    for i in range(20):
        sample = sample_days(days, labels, i)
        counts = np.bincount(sample, minlength=5)
        assert counts[0] == counts[1] == counts[2] and counts[3] == counts[4]
        assert counts[0] + counts[3] == 2
        assert set(labels[sample]) == {0, 1}
    with pytest.raises(ValueError, match="variation"):
        sample_days(days, np.zeros_like(days), 1)
    ids = np.array([8, 7, 6, 2, 1])
    scores = np.array([0.7, 0.7, 0.1, 0.2, 0.3])
    assert daily_ranks(scores, days, ids).tolist() == [2, 1, 3, 2, 1]
    scores[1] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        daily_ranks(scores, days, ids)


def test_forward_calendar():
    x, y, t, ids = load(ROOT)
    truth, dates = calendar()
    assert len(dates) == 86 and len(truth) == 1567
    assert [truth[k] for k in ids] == list(zip(t, y))
    for tr, te in blocks(t):
        assert max(t[tr]) < min(t[te])
        with pytest.raises(ValueError, match="overlap"):
            refit(x[tr], y[tr], t[tr], x[te], np.repeat(max(t[tr]), len(te)), ids[te], 0)

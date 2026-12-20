"""Cross-check continuous sensitivity draws with the existing stack solver."""

import json

import numpy as np
import pytest

from research.film_grid import arrays, reference, SOURCE
from research.film_process import band_means, draws, settings, summarize


def test_disturbance_scenarios_and_solver():
    data = json.loads(SOURCE.read_bytes())
    lam, indices = arrays(data)
    pair = ["TiO2", "SiO2"]
    samples = draws(8)
    for mode in range(3):
        args = settings(samples, 70, 9, 100, 56, mode)
        angle, a, b = args
        assert (
            max(abs(a - 100)) <= 9
            and max(abs(b - 56)) <= 9
            and min(angle) >= 0
            and max(angle) <= 70
        )
        if mode:
            assert np.allclose(a - 100, (b - 56) * (1 if mode == 1 else -1))
        expected = band_means(lam, indices, pair, *args)
        for j in range(0, len(samples), 17):
            assert expected[j] == pytest.approx(
                reference(lam, indices, pair, [a[j], b[j]], angle[j]), abs=2e-12
            )
        q50, q95, q99, high, index, *counts = summarize(lam, indices, pair, args)
        assert q50 <= q95 <= q99 <= high and index == int(expected.argmax())
        assert counts == sorted(counts) and counts[-1] <= len(samples)
    rows = [summarize(lam, indices, pair, settings(samples, 0, 0, 100, 56, m)) for m in range(3)]
    assert rows[0] == rows[1] == rows[2] and rows[0][0] == rows[0][3]

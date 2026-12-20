"""Independent solver parity and exhaustive small-grid comparison."""

import json
import numpy as np
import pytest

from research.film_grid import arrays, compile_grid, reference, select, surface, SOURCE


def test_kernel_agrees_for_all_pairs(tmp_path):
    data = json.loads(SOURCE.read_bytes())
    lam, indices = arrays(data)
    kernel = compile_grid(tmp_path)
    axis = np.array([1.0, 10.0, 43.125, 92.0, 144.625, 209.0])
    for design in data["designs"]:
        pair = design["films"]
        for a in [0, 35, 70]:
            values = surface(kernel, lam, indices, pair, axis, a)
            for i, j in [(0, 1), (1, 5), (5, 2), (4, 3), (3, 0), (2, 4)]:
                assert values[i, j] == pytest.approx(
                    reference(lam, indices, pair, [axis[i], axis[j]], a), abs=2e-12
                )


def test_robust_minimum_checks_interior_and_budget():
    axis = np.arange(1, 85, 1.0)
    field = np.random.default_rng(901).uniform(size=(3, len(axis), len(axis)))
    rows = select(field.max(axis=0), field.argmax(axis=0), axis, 1)
    for offset in [0, 2, 6, 9]:
        for j, budget in enumerate([100, 150, 200, 400]):
            u, v, w, angle, x, y = rows[offset * 4 + j]
            expected = min(
                (
                    field[:, i - offset : i + offset + 1, k - offset : k + offset + 1].max(),
                    axis[i],
                    axis[k],
                )
                for i in range(9, len(axis) - 9)
                for k in range(9, len(axis) - 9)
                if axis[i] + axis[k] <= budget
            )
            assert (w, u, v) == expected
            assert field[angle, int(x) - 1, int(y) - 1] == w
            assert abs(x - u) <= offset and abs(y - v) <= offset

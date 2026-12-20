import json

import numpy as np
import pytest

from research.sky_guard import candidates, preflight, evaluate
from research.sources import ATLAS


def test_layout_exclusion_and_no_drain_input():
    values = np.array([[1.0, 0.1, 0.5], [2.0, -0.5, 0.1], [0.2, -0.3, 1.0]])
    group = [
        ("test", "a", [1000, 1000], None, None),
        ("a2", "a", [100, 100], None, None),
        ("b", "b", [0.1, 0.2], None, None),
        ("b2", "b", [0.3, 0.4], None, None),
        ("c", "c", [0.4, 0.1], None, None),
    ]
    train = candidates(group, "a")
    assert np.allclose(train, [[0.2, 0.3], [0.4, 0.1]])
    with pytest.raises(ValueError, match="channel"):
        preflight(values, values, train, 1)
    a = preflight(values, values[:, 1:], train, 1)
    b = preflight(values, values[:, 1:] * 2, train, 1)
    assert np.allclose(a[0], b[0]) and a[2] == b[2]
    assert b[3] == pytest.approx(2 * a[3])


def test_recompute_full_archive():
    result = evaluate()
    released = json.loads((ATLAS / "sky_guard.json").read_bytes())
    assert result["base"] == released["base"]
    assert result["records"].keys() == released["records"].keys()
    for key, row in result["records"].items():
        assert row == pytest.approx(released["records"][key], rel=1e-9, abs=1e-10)

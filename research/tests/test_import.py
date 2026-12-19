"""Offline regeneration tests using miniature, in-memory inputs."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest

from research.alexandria import entries, signature
from research.audit import compare
from research.hulls import reconstruct
from research.yield_study import blocks


def test_nonstandard_nan_and_streaming_across_chunks():
    buf = (
        b'{"entries": ['
        + json.dumps({"x": "NaN", "big": "a" * (1 << 20)}).encode()
        + b',{"x":NaN}]}'
    )
    rows = list(entries(io.BytesIO(buf)))
    assert len(rows) == 2 and rows[0]["x"] == "NaN" and rows[1]["x"] is None
    with pytest.raises(ValueError):
        list(entries(io.BytesIO(b'{"entries":[{"x":3}')))


def test_composition():
    assert signature({"O": 6, "Ga": 4}) == "Ga2O3"
    assert signature({"Si": 8}) == "Si1"
    with pytest.raises(ValueError):
        signature({"O": 0.5})


def test_hull_balance_and_metastability():
    rows = [
        dict(id=str(i), composition=key, total=e, formation=e)
        for i, (key, e) in enumerate(
            [("Si1", 0.0), ("C1", 0.0), ("C1Si1", -1.0), ("C1Si1", -0.88), ("C1Si3", -0.25)]
        )
    ]
    reconstruct(rows)
    assert rows[2]["above_formation"] == 0
    assert rows[3]["above_formation"] == pytest.approx(0.12)
    assert rows[4]["above_formation"] == pytest.approx(0.25)
    assert dict(rows[4]["mixture"]) == {"0": 0.5, "2": 0.5}


def test_audit_conservation():
    r = compare(
        [{"old_hull": a, "hull": b} for a, b in [(0, 0.05), (0.2, 0), (0.03, 0.1), (0.3, 0.2)]],
        0.05,
    )
    assert r["prior"] == r["current"] == 2
    assert r["both"] == r["added"] == r["dropped"] == 1


def test_day_blocks_are_strictly_forward():
    days = np.repeat(np.arange(32), 3)
    held = set()
    for train, test in blocks(days):
        assert days[train[-1]] < days[test[0]]
        assert not set(days[test]) & held
        held.update(days[test])

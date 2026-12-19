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


def test_projection_checks_both_manifest_and_cache(tmp_path):
    import bz2
    from research.alexandria import prepare, digest

    cell = dict(
        data=dict(mat_id="abc", formula="Si", spg=227, nsites=2),
        composition={"Si": 2},
        structure={"lattice": {"volume": 40}},
    )
    compressed = tmp_path / "alexandria_00000.json.bz2"
    compressed.write_bytes(bz2.compress(json.dumps(dict(entries=[cell])).encode()))
    meta = prepare((tmp_path, 0, None, False))
    assert prepare((tmp_path, 0, meta, False)) == meta
    table = tmp_path / "00000.csv"
    stamp = tmp_path / "00000.json"
    table.write_text("invalid")
    stamp.write_text(json.dumps(dict(meta, projection=digest(table))))
    assert prepare((tmp_path, 0, meta, False)) == meta
    assert table.read_text().startswith("abc,Si,Si1")
    with pytest.raises(ValueError, match="Projection"):
        prepare((tmp_path, 0, dict(meta, projection="bad"), False))
    assert digest(table) == meta["projection"]


def test_reactions_use_atom_fractions_and_exclude_individual_phases():
    from research.competition import routes

    rows = [
        dict(id=str(i), composition=k, formation=e)
        for i, (k, e) in enumerate([("O1", 0), ("Si1", 0), ("O1Si1", -1), ("O1Si1", -0.9)])
    ]
    r = routes("O2Si1", rows)
    assert r[0]["fractions"] == pytest.approx({"2": 2 / 3, "0": 1 / 3})
    assert r[1]["fractions"] == pytest.approx({"3": 2 / 3, "0": 1 / 3})
    with pytest.raises(ValueError, match="Infeasible"):
        routes("O2Si1", rows[1:])


def test_gmin_uses_signed_drain_to_body_voltage():
    import gzip
    from research.gmin import audit
    from research.sources import ATLAS
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "gf180/comparisons.csv.gz"
    with gzip.open(path, "rt") as f:
        assert len(f.readline().split(",")) == 11
    report = audit(path)
    assert report == json.loads((ATLAS / "devices.json").read_text())["sensitivity"]
    assert report["small"]["within_one_percent"] == report["small"]["n"]
    assert report["above_microamp"]["exceeds"] == 0


def test_evidence_is_built_from_released_inputs():
    from research.evidence import build
    from research.investigate import catalog, answer

    rows = catalog()
    assert rows == build()
    result = answer(rows, "What is the sensitivity to GMIN?")
    assert result["selected"] == "gmin" and "devices" in result["evidence"]["sources"]
    assert answer(rows, "unsupported inquiry")["evidence"] is None


def test_effective_spacing_in_a_nonorthogonal_cell():
    from research.recheck import density
    from research.reaction_dft import mesh

    s = {"lattice": [[7.0, 0.0, 0.0], [6.0, 4.0, 0.0], [6.0, 2.0, 3.5]]}
    grid, step = density(s)
    assert 0 < step <= 0.18 and all(i % 4 == 0 for i in grid)
    assert min(mesh(s, "coarse")) >= 1

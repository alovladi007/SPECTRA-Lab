"""Offline composition inputs and scoring coverage."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import numpy as np
import pytest

from research import blind
from research.tests.check_crystal_replay import compare, cutoff, export_prompts, support_masks


def test_exact_tie_at_the_review_budget():
    scores = np.array([4, 3, 3, 3, *([0] * 16)], dtype=np.float32)
    labels = np.array([1, 0, 1, 1, *([0] * 16)])
    d = cutoff(scores, labels, 1.0)
    assert (d["budget"], d["group"], d["slots"]) == (2, 3, 1)
    assert (d["fewest"], d["most"], d["replay_hits"], d["original_hits"]) == (1, 2, 1, 2)
    assert d["mean"] == pytest.approx(1 + 2 / 3)
    scores[2] = np.nextafter(scores[2], np.float32(4))
    d = cutoff(scores, labels, 0.5)
    assert d["group"] == 1 and d["fewest"] == d["most"] == d["replay_hits"] == 2
    assert d["original_hits"] == 1
    with pytest.raises(ValueError):
        cutoff(scores, labels[:-1], 1.0)


def test_training_metric_preserves_original_order_at_ties():
    pytest.importorskip("torch")
    from research.composition import evaluate

    # Put the only positive in the second tied position, beyond this budget.
    # The joint evaluator also computes Brier loss, so these must be probabilities.
    probabilities = np.array([0.9, 0.7, 0.7, 0.7, *([0.1] * 16)], dtype=np.float32)
    scores = np.repeat(probabilities[:, None], 3, axis=1)
    labels = np.zeros_like(scores, dtype=np.float32)
    labels[2] = 1
    for a, b in ((1, 2), (2, 1)):
        summary = evaluate(labels, scores)
        assert all(r["precision_at_10pct"] == float(labels[1, 0]) / 2 for r in summary.values())
        labels[[a, b]] = labels[[b, a]]


@pytest.fixture()
def source(tmp_path, monkeypatch):
    db = tmp_path / "alexandria.sqlite"
    with closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE source (shard,sha256,rows)")
        con.execute("INSERT INTO source VALUES(0,'original',2)")
        con.execute("CREATE TABLE material (composition,system,sg,gap,hull,shard,ordinal)")
        con.executemany(
            "INSERT INTO material VALUES(?,?,?,?,?,?,?)",
            [("Si1", "Si", 227, 0.5, 0.05, 0, 0), ("O2Si1", "O-Si", 222, 0.0, 0.06, 0, 1)],
        )
        con.commit()
    manifest = tmp_path / "alexandria.json"
    manifest.write_text(json.dumps([dict(sha256="original", rows=2)]))
    (tmp_path / "population.json").write_text('{"rows":2}')
    (tmp_path / "ensemble.json").write_text('{"elements":["_", "O", "Si"]}')
    monkeypatch.setattr(blind, "MANIFEST", manifest)
    monkeypatch.setattr(blind, "ATLAS", tmp_path)
    expected = np.zeros((2, 28), dtype=np.int16)
    for i, system in enumerate(("Si", "O-Si")):
        expected[i, 25] = int(sha256(system.encode()).hexdigest()[:8], 16) % 10
    expected[:, 0:2] = [[2, 0], [1, 2]]
    expected[:, 12:14] = [[1, 0], [2, 1]]
    expected[:, 24] = [227, 222]
    expected[:, 26:] = [[1, 1], [0, 0]]
    ref = tmp_path / "reference.npy"
    np.save(ref, expected)
    (tmp_path / "symmetry.json").write_text(json.dumps({"identity": {"input": blind.digest(ref)}}))
    return db, expected


def test_restored_array_and_changed_database(source, tmp_path):
    db, expected = source
    before = blind.digest(db)
    blind.restore_array(db, tmp_path)
    path = tmp_path / "training.npy"
    np.testing.assert_array_equal(np.load(path), expected)
    assert blind.digest(db) == before
    files = set(tmp_path.iterdir())
    with closing(sqlite3.connect(db)) as con:
        con.execute("UPDATE material SET gap=0 WHERE ordinal=0")
        con.commit()
    with pytest.raises(ValueError, match="differs"):
        blind.restore_array(db, tmp_path)
    assert set(tmp_path.iterdir()) == files
    np.testing.assert_array_equal(np.load(path), expected)


def test_trainer_preserves_csv_precedence(source, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from research import composition

    _, expected = source
    monkeypatch.setattr(composition, "MANIFEST", blind.MANIFEST)
    composition.make_arrays(tmp_path)
    (tmp_path / "00000.csv").write_text("not part of this release")
    blind.MANIFEST.write_text(json.dumps([dict(rows=2, projection="0" * 64)]))
    with pytest.raises(ValueError, match="Unexpected projection"):
        composition.make_arrays(tmp_path)
    np.testing.assert_array_equal(np.load(tmp_path / "training.npy"), expected)


def test_support_and_masked_outputs(source, tmp_path):
    _, rows = source
    prompt = tmp_path / "prompts.tsv"
    net = dict(elements=["_", "O", "Si"], element_rows=[0, 20, 30], space_group_rows=[0] * 231)
    net["space_group_rows"][227] = 2
    export_prompts(rows, net, prompt)
    assert prompt.read_bytes() == b"Si1\t227\nO2Si1\t222\n"
    masks = support_masks(rows, net)
    assert masks["crystal"].tolist() == [True, False]
    assert masks["blind"].tolist() == [True, True]
    expected = np.array([[0.7, 0.4, 0.3], [0.0, 0.7, 0.6]])
    with pytest.raises(ValueError, match="coverage"):
        compare(expected, expected, masks["crystal"])
    actual = expected.copy()
    actual[1] = np.nan
    assert compare(actual, expected, masks["crystal"])["errors_above_tolerance"] == 0
    with pytest.raises(ValueError, match="coverage"):
        compare(actual, expected, masks["blind"])
    actual[0, 2] = 0.6
    result = compare(actual, expected, masks["crystal"])
    assert result["errors_above_tolerance"] == 1
    assert result["changed_at_half"] == [0, 0, 1]
    net["element_rows"][1] = 0
    assert support_masks(rows, net)["blind"].tolist() == [True, False]

"""Cohort and evidence tests without loading a decoder checkpoint."""

import numpy as np

from research.classify_titles import related
from research.topics import cohort, key, paired, quality


def test_title_splits_and_normalized_duplicates():
    labels, parts = cohort()
    assert len(labels) == 12
    assert [len(p) for p in parts] == [2880, 384, 720]
    assert len({key(t) for part in parts for _, t, _, _ in part}) == 3984
    for split, (first, last) in zip(parts, [(1900, 2020), (2021, 2022), (2023, 2026)]):
        assert all(first <= y <= last for _, _, _, y in split)
        assert len(set(np.bincount([row[2] for row in split]))) == 1


def test_comparison_and_source_grounding():
    labels = np.arange(12)
    truth = np.eye(len(labels))
    bad = np.roll(truth, 4, axis=1)
    assert quality(labels, truth)["correct"] == 12
    assert paired(labels, truth, bad) == [1.0, 1.0]
    docs = [
        ("doi1", "thin film growth", 1990, "", 0, ["a"]),
        ("doi2", "thin film design", 2024, "", 0, ["b"]),
    ]
    records = related(["thin film growth", "ZZZZZ"], [[0.1, 0.9], [0.2, 0.8]], docs, ["a", "b"])
    assert [r["doi"] for r in records[0]["references"]] == ["doi2"]
    assert records[1]["references"] == []

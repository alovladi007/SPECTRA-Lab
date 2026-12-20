"""Test the title replay checks without requiring the large checkpoint."""

import numpy as np
import pytest

from research.tests.check_topic_replay import compare_scores, keep_batches


def test_keep_original_prefix_neighbors():
    rng = np.random.default_rng(837)
    for length in [1, 5, 12, 13, 59, 399, 3984]:
        lengths = rng.integers(5, 28, length)
        for start in {0, length // 3, length - 1, max(0, length - 720)}:
            keep = keep_batches(lengths, start)
            assert keep == sorted(set(keep))
            assert keep[-(length - start) :] == list(range(start, length))
            for k in set(lengths):
                full = np.flatnonzero(lengths == k).tolist()
                groups = [full[i : i + 12] for i in range(0, len(full), 12)]
                want = [group for group in groups if any(j >= start for j in group)]
                take = [j for j in keep if lengths[j] == k]
                assert [take[i : i + 12] for i in range(0, len(take), 12)] == want
    for bad in [([], 0, 12), ([1], 1, 6), ([1], -1, 1), ([1], 0, 0)]:
        with pytest.raises(ValueError):
            keep_batches(*bad)


def test_magnitude_label_and_set_changes_are_separate():
    z = np.zeros((3, 12))
    z[:, :4] = [0.4, 0.3, 0.2, 0.1]
    changed = z.copy()
    changed[0, :2] = [0.3, 0.4]
    changed[1, 2:4] = [0.1, 0.2]
    changed[2, :2] += [1e-6, -1e-6]
    labels = np.array([1, 3, 2])
    report = compare_scores(changed, z, labels)
    assert report["titles"] == 3 and report["scores"] == 36
    assert report["outside_tolerance"] == 4
    assert report["changed_labels"] == 1
    assert report["changed_top_three_sets"] == 1
    assert report["correct"] == 1
    assert report["top_three_correct"] == 3
    assert report["max_absolute_error"] == pytest.approx(0.1)
    # Stable source order breaks score ties.
    z[0, :2] = 0.35
    assert compare_scores(z, z, labels)["correct"] == 0


def test_reject_partial_or_invalid_results():
    z = np.eye(12)
    labels = np.arange(12)
    for bad in (np.inf, -0.1, 1.2, np.nan):
        broken = z.copy()
        broken[5, 5] = bad
        with pytest.raises(ValueError):
            compare_scores(z, broken, labels)
        with pytest.raises(ValueError):
            compare_scores(broken, z, labels)
    with pytest.raises(AssertionError):
        compare_scores(z * 0.8, z, labels)
    with pytest.raises(ValueError):
        compare_scores(z[:-1], z, labels)
    with pytest.raises(ValueError):
        compare_scores(z, z, labels + 1)

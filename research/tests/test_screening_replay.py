"""The screening audit must detect reordered shortlists and score drift."""

import pytest

from research.tests.check_screening_replay import compare


def test_stable_boundary_and_top_budget():
    scores = [4, 3, 3, 3, *([0] * 16)]
    rows = [{"target": int(i in (0, 1, 5)), "lora": value} for i, value in enumerate(scores)]
    equal = compare(rows, "lora", scores)
    assert equal["budget"] == equal["archived_hits"] == equal["replay_hits"] == 2
    assert equal["selected_overlap"] == 2 and not equal["outside_tolerance"]
    scores[2] += 1e-6
    shifted = compare(rows, "lora", scores)
    assert shifted["selected_overlap"] == 1 and shifted["outside_tolerance"] == 0
    assert shifted["replay_hits"] == 1
    scores[8] += 0.01
    assert compare(rows, "lora", scores)["outside_tolerance"] == 1


def test_reject_misaligned_and_nonfinite_predictions():
    rows = [dict(target=1, base=0.3), dict(target=0, base=-0.2)]
    for preds in ([0.3], [0.3, -0.2, 0], [0.3, float("nan")], [float("inf"), 0.3]):
        with pytest.raises(ValueError):
            compare(rows, "base", preds)

"""The screening audit must detect reordered shortlists and score drift."""

import json
import random
import sys
from types import SimpleNamespace

import pytest

from research.tests import check_screening_replay as replay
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


def test_all_shortlist_differences_match_independent_prefix_sets():
    rng = random.Random(137)
    for n in (1, 2, 20, 101):
        rows = [dict(id=str(i), system="Si", target=i % 2, base=rng.randrange(5)) for i in range(n)]
        old = sorted(range(n), key=lambda i: (-rows[i]["base"], i))
        for scores in ([row["base"] for row in rows], [rng.randrange(4) for _ in rows]):
            new = sorted(range(n), key=lambda i: (-scores[i], i))
            expected = []
            for k in range(1, n + 1):
                before, after = set(old[:k]), set(new[:k])
                if before != after:
                    expected.append(
                        dict(
                            budget=k,
                            replacements=len(before - after),
                            hit_change=sum(rows[i]["target"] for i in after)
                            - sum(rows[i]["target"] for i in before),
                        )
                    )
            budget = max(1, n // 10)
            result = replay.ranking_details(rows, "base", scores, budget)
            assert result["changed_budgets"] == expected
            for i, record in enumerate(result["records"]):
                assert record["id"] == str(i)
                assert record["archived_rank"] == old.index(i) + 1
                assert record["replay_rank"] == new.index(i) + 1
                if i in set(old[:budget]) - set(new[:budget]):
                    assert record["selection"] == "left"
                elif i in set(new[:budget]) - set(old[:budget]):
                    assert record["selection"] == "entered"
                else:
                    assert record["selection"] == "unchanged"


def test_drift_report_precedes_failure_and_never_overwrites(tmp_path, monkeypatch):
    rows = [dict(id=f"agm{i}", system="Ga-N", target=int(i == 0), ngram=1.0) for i in range(10)]
    groups = ([], [], [(r["id"], "", r["target"], "Ga-N") for r in rows])
    monkeypatch.setattr(replay, "inputs", lambda *_: ({"test_sha256": "a" * 64}, groups, rows))
    monkeypatch.setattr(replay, "control", lambda *_: [1, 1 + 1e-6] + [1] * 8)
    out = tmp_path / "audit.json"
    with pytest.raises(AssertionError, match="ngram"):
        replay.run(tmp_path, "0.5B", control_only=True, output=out)
    original = out.read_bytes()
    doc = json.loads(original)
    assert doc["failed_predictors"] == ["ngram"]
    assert doc["test_sha256"] == "a" * 64
    audit = doc["predictors"]["ngram"]
    assert audit["summary"]["outside_tolerance"] == 0
    assert audit["changed_budgets"] == [dict(budget=1, replacements=1, hit_change=-1)]
    assert audit["records"][0]["selection"] == "left"
    assert audit["records"][1]["selection"] == "entered"
    with pytest.raises(FileExistsError):
        replay.run(tmp_path, "0.5B", control_only=True, output=out)
    assert out.read_bytes() == original
    with pytest.raises(ValueError, match="requires replayed scores"):
        replay.run(tmp_path, "0.5B", inputs_only=True, output=tmp_path / "invalid.json")


def test_full_report_retains_all_predictors_and_runtime(tmp_path, monkeypatch):
    scores = [1.0, 0.0, -0.25, -1.0]
    rows = [
        dict(id=str(i), system="Si", target=i % 2, ngram=s, base=s, lora=s)
        for i, s in enumerate(scores)
    ]
    release = dict(test_sha256="a" * 64, weights_sha256="b" * 64, adapter_sha256="c" * 64)
    groups = ([], [], [(r["id"], "", r["target"], "Si") for r in rows])
    monkeypatch.setattr(replay, "inputs", lambda *_: (release, groups, rows))
    monkeypatch.setattr(replay, "control", lambda *_: scores)
    # A swap below the first rank is visible even with an unchanged top pick.
    monkeypatch.setattr(replay, "neural", lambda *_: (scores, [1.0, -0.25, 0.0, -1.0]))
    runtime = SimpleNamespace(
        __version__="fixture",
        backends=SimpleNamespace(cpu=SimpleNamespace(get_cpu_capability=lambda: "fixture")),
        get_num_threads=lambda: 2,
    )
    monkeypatch.setitem(sys.modules, "torch", runtime)
    monkeypatch.setenv("ONEDNN_MAX_CPU_ISA", "AVX2")
    out = tmp_path / "scores.json"
    with pytest.raises(AssertionError, match="lora"):
        replay.run(tmp_path, "1.5B", output=out)
    report = json.loads(out.read_bytes())
    assert report["runtime"]["onednn_max_cpu_isa"] == "AVX2"
    assert report["runtime"]["device"] == "cpu"
    assert report["adapter_sha256"] == release["adapter_sha256"]
    assert report["failed_predictors"] == ["lora"]
    assert set(report["predictors"]) == {"base", "ngram", "lora"}
    result = report["predictors"]["lora"]
    assert result["summary"]["selected_overlap"] == result["summary"]["budget"] == 1
    assert result["changed_budgets"] == [dict(budget=2, replacements=1, hit_change=-1)]

"""Exercise checkpoint reconciliation without fitting or writing the atlas."""

from collections import defaultdict
import json

import pytest

from research.checkpoints import compare, families, feedback, frozen, overlay


def test_composition_cursor_and_counts(tmp_path):
    data = frozen("family_study")
    state = {key: data.pop(key) for key in ("all", "linked")}
    state["last"] = "Zr1"
    path = tmp_path / "progress.json"

    def save():
        path.write_text(json.dumps(dict(identity=data, state=state)))

    save()
    assert families(tmp_path) == 5777914
    state["last"] = "Zn1"
    save()
    with pytest.raises(ValueError, match="cursor"):
        families(tmp_path)
    state["last"] = "Zr1"
    state["all"][0]["windows"][3]["crosses"] += 1
    save()
    with pytest.raises(ValueError, match="progress.json"):
        families(tmp_path)


def test_wafer_batch_completeness_and_exact_values(tmp_path):
    data = frozen("overlay_study")
    batches = defaultdict(list)
    for row in data.pop("rows"):
        key = f"trial-{row['order']}-{int(row['robust'])}-{row['scenario']}.json"
        batches[key].append(row)
    for name, rows in batches.items():
        (tmp_path / name).write_text(json.dumps({"signature": data, "batch": rows}))
    assert overlay(tmp_path) == 648
    path = tmp_path / "trial-3-1-2.json"
    packet = json.loads(path.read_bytes())
    path.unlink()
    with pytest.raises(ValueError, match="621 matched configurations, missing trial-3-1-2"):
        overlay(tmp_path)
    assert not path.exists()
    packet["batch"][0]["mcSE"] += 1e-8
    path.write_text(json.dumps(packet))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="trial-3-1-2"):
        overlay(tmp_path)
    assert path.read_bytes() == before


def test_missing_rank_cache_never_starts_a_fit(tmp_path):
    with pytest.raises(FileNotFoundError, match="run-"):
        feedback(tmp_path)
    assert not list(tmp_path.iterdir())


def test_compare_distinguishes_counts_from_flags():
    with pytest.raises(ValueError, match="differs"):
        compare("test", {"ranks": [True]}, {"ranks": [1]})

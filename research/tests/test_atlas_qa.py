"""Exercise the source-derived supervised data path without the large DB."""

from contextlib import closing
import json
import pickle
import sqlite3

import pytest

from app.ml.rlhf.atlas_pairs import (
    AtlasPairs,
    SPLITS,
    RID,
    TASKS,
    db,
    example,
    grade,
    prepare,
    sha,
    split,
    task_for,
)
from research.atlas_qa import audit


def make_database(tmp_path):
    path = tmp_path / "sample.sqlite"
    systems = {split(f"X-{i}"): f"X-{i}" for i in range(100)}
    assert set(systems) == set(SPLITS)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE material(id,formula,system,sg,gap,direct,hull,shard,ordinal,formation)"
        )
        for k in range(90):
            conn.execute(
                "INSERT INTO material VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    str(k),
                    "X",
                    systems[SPLITS[k % 3]],
                    123,
                    0.5,
                    0.6,
                    None if k < 20 else 0.05,
                    0,
                    k,
                    -k / 100,
                ),
            )
        conn.commit()
    return path


def test_offsets_and_errors(tmp_path):
    path = make_database(tmp_path)
    folder = tmp_path / "output"
    with pytest.raises(ValueError, match="release"):
        prepare(path, folder)
    expected = sha(path)
    manifest = prepare(path, folder, expected=expected)
    with pytest.raises(FileExistsError):
        prepare(path, folder, expected=expected)
    report = audit(path, folder, expected=expected)
    assert len(report["examples"]) == 9
    assert 0 <= report["baseline_correct"]["test"] < 30
    with closing(db(path)) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM material")
    seen = set()
    for s in SPLITS:
        pairs = AtlasPairs(path, folder, s, expected=expected)
        assert len(pairs) == 30 == manifest["partitions"][s]["n"]
        for item in pairs:
            assert item["split"] == s
            assert item["source"]["id"] not in seen
            seen.add(item["source"]["id"])
            assert grade(item, item["response"]) == "correct"
        with closing(pickle.loads(pickle.dumps(pairs))) as restored:
            assert restored[3] == pairs[3]
        with closing(AtlasPairs(path, folder, s, limit=2, expected=expected)) as subset:
            assert subset[1] == pairs[15]
        with pytest.raises(IndexError):
            pairs[-1]
        pairs.close()
    assert len(seen) == 90
    for n in [0, -10, 31]:
        with pytest.raises(ValueError):
            AtlasPairs(path, folder, "train", expected=expected, limit=n)
    wrong = folder / "train.u32"
    wrong.write_bytes(RID.pack(1) + wrong.read_bytes()[4:])
    with pytest.raises(ValueError, match="Corrupt"):
        AtlasPairs(path, folder, "train", expected=expected)
    manifest["partitions"]["train"]["sha256"] = sha(wrong)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with closing(AtlasPairs(path, folder, "train", expected=expected)) as damaged:
        with pytest.raises(ValueError, match="leakage"):
            damaged[0]
    with pytest.raises(ValueError, match="membership"):
        audit(path, folder, expected=expected)


@pytest.mark.parametrize("task", TASKS)
def test_units_missing_and_boundaries(task):
    i = next(i for i in range(1000) if task_for(0, i) == task and i % 4 == 2)
    base = ["record", "Si", "Si", 227, 0.5, 0.5, 0.05, 0, i]

    def decision(row):
        return json.loads(example(row)["response"])["decision"]

    assert decision(base) == "yes"
    base[5] = 0.49999
    base[6] = 0.05000001
    assert decision(base) == "no"
    base[5] = base[6] = None
    assert decision(base) == "unknown"
    base[4] = float("inf")
    with pytest.raises(ValueError):
        example(base)


def test_grade():
    item = {"response": '{"id":"agm","decision":"no"}'}
    assert grade(item, '{ "decision":"no", "id":"agm" }') == "correct"
    assert grade(item, '{"id":"agm","decision":"yes"}') == "wrong_decision"
    assert grade(item, '{"id":"wrong","decision":"no"}') == "wrong_source"
    for bad in [
        "",
        None,
        "a" * 1025,
        "[]",
        "[",
        '{ "id":"agm","decision":"Yes"}',
        '{"id":"agm","id":"agm","decision":"no"}',
        '{"id":"agm","decision":"no","evidence":true}',
        '{"id":"agm","decision":null}',
    ]:
        assert grade(item, bad) == "invalid"


def test_contrasts(tmp_path):
    from io import StringIO
    from app.ml.rlhf.contrast import Contrasts, build
    from research.compare_units import evaluate, export, sequence, parse

    path = make_database(tmp_path)
    folder = tmp_path / "pairs"
    expected = sha(path)
    manifest = build(path, folder, expected=expected)
    assert manifest["partitions"]["test"]["n"] == 30
    with pytest.raises(ValueError, match="manifest"):
        AtlasPairs(path, folder, "test", expected=expected)
    with closing(Contrasts(path, folder, "test", limit=4, expected=expected)) as data:
        assert data.groups == 4 and len(data) == 12
        a, b, c = data[0], data[1], data[2]
        assert a["source"] == b["source"][::-1]
        assert {json.loads(v["response"])["decision"] for v in [a, b, c]} == {
            "yes",
            "no",
            "unknown",
        }
        with pytest.raises(IndexError):
            data[12]
        raw = evaluate(data)
        assert raw["verified"] == 12 and raw["masked_correct"] == 4
        buf = StringIO()
        export(data, buf)
        assert all(set(json.loads(row)) == {"prompt"} for row in buf.getvalue().splitlines())
        answers = "".join(parse(r) + "\n" for trio in sequence(data) for r in trio)
        summary = evaluate(data, StringIO(answers))
        assert summary["complete"] == 4 and summary["reversed_correct"] == 4
        assert summary["prompt_sha256"] == raw["prompt_sha256"]
        with pytest.raises(ValueError):
            evaluate(data, StringIO(answers + "\n"))
        with pytest.raises(ValueError):
            evaluate(data, StringIO(answers[:50]))


def test_roundoff_and_ties():
    from app.ml.rlhf.contrast import comparison, value
    from research.compare_units import parse

    a = ["a", "Si", "Si", 227, 0.0, 1.0, 0.0, 0, 3, -1.000000001]
    b = ["b", "Si", "Si", 227, 0.0, 1.0, 0.0, 0, 9, -1.0]
    assert value(0.00000002, True) == "0.00002000"
    assert json.loads(parse(comparison(a, b, 0)))["decision"] == "no"
    assert json.loads(parse(comparison(a, b, 1)))["decision"] == "yes"
    b[-1] = a[-1]
    with pytest.raises(ValueError):
        comparison(a, b, 0)

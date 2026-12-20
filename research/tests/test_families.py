"""Check fixed-composition comparisons independently on small and incomplete families."""

from itertools import combinations
from random import Random
import sqlite3

import pytest

from research.family_catalog import pack
from research.family_checks import check_counts
from research.family_study import accumulate, empty, start, walk, WINDOWS, SPREADS


def test_missing_gap_still_defines_energy_minimum():
    summary = empty()
    accumulate(summary, [(20, None, -2), (22, 0.1, -1.95), (20, 1.4, None), (20, 0, -1.95)])
    check_counts(summary)
    assert summary["missingEither"] == 2
    assert summary["windows"][WINDOWS.index(25)]["represented"] == 0
    box = summary["windows"][WINDOWS.index(50)]
    assert box["compared"] == box["positive"] == box["crosses"] == 1
    assert box["spread"] == [1, 0, 0, 0, 0]
    assert box["withinGroup"] == [0] * len(SPREADS)


def test_pair_enumeration_agrees_with_cumulative_extrema():
    random = Random(8197)
    for _ in range(90):
        rows = [
            (
                random.choice([None, 0, 1, 1, 2, 231]),
                random.choice([0, 0.0001, 0.1, 0.6, 1.85, 2, None]),
                random.choice([-0.5, -0.49, -0.48, -0.475, -0.45, -0.399, None]),
            )
            for _ in range(random.randrange(1, 21))
        ]
        reference = min((x for _, _, x in rows if x is not None), default=0)
        summary = empty()
        accumulate(summary, rows)
        check_counts(summary)
        for window, box in zip(WINDOWS, summary["windows"], strict=True):
            available = [
                (sg, gap)
                for sg, gap, energy in rows
                if gap is not None
                and energy is not None
                and round(1000 * (energy - reference)) <= window
            ]
            assert box["records"] == len(available)
            assert box["compared"] == int(len(available) >= 2)
            for i, delta in enumerate(SPREADS):
                pairs = [
                    (sa, sb)
                    for (sa, a), (sb, b) in combinations(available, 2)
                    if round(abs(a - b), 8) >= delta
                ]
                assert box["spread"][i] == bool(pairs)
                assert box["withinGroup"][i] == any(a == b and a in range(1, 231) for a, b in pairs)


def test_pause_only_between_formulas_and_pack_in_energy_order():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE material(id,composition,sg,gap,direct,hull,formation,shard,ordinal);
        CREATE INDEX family ON material(composition,sg);
        INSERT INTO material VALUES('agm000000001','C1',1,0,0,0,0,0,0);
        INSERT INTO material VALUES('agm000000002','B1N1',2,1,1,0,-1,0,1);
        INSERT INTO material VALUES('agm000000003','B1N1',3,2,2,0,-2,0,2);
        INSERT INTO material VALUES('agm000000004','C1',1,2,2,0,0,0,3);
    """)
    expected, resumed = start(), start()
    walk(db, {"C1"}, expected, lambda state: None)

    def pause(state):
        assert state["last"] == "B1N1"
        raise InterruptedError

    with pytest.raises(InterruptedError):
        walk(db, {"C1"}, resumed, pause, 1)
    walk(db, {"C1"}, resumed, lambda state: None)
    assert expected == resumed
    assert resumed["all"][0]["windows"][0]["withinGroup"] == [1] * len(SPREADS)
    assert resumed["linked"][1]["records"] == 0
    data = pack(db, ["B1N1", "C1"])
    assert data["offsets"] == [0, 2, 4]
    assert data["columns"]["id"] == [3, 2, 1, 4]
    with pytest.raises(ValueError, match="No results"):
        pack(db, ["missing"])
    db.close()

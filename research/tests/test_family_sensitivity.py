"""Independent checks for gap spread, matched support and sampling intensity."""

from collections import Counter
from contextlib import closing
import csv
import io
from itertools import combinations
from random import Random
import sqlite3

import pytest

from research.family_sensitivity import (
    SPREADS,
    WINDOWS,
    observe,
    reconcile,
    report,
    scan,
    strata,
    summarize,
    write_csv,
)


def test_window_anchors_ties_and_missing_values():
    # The lowest energy anchors even without a gap. Unknown groups cannot
    # provide a within-group pair, even if their codes are identical.
    rows = [(-1, None, 1), (-0.95, 0, 0), (-0.95, 0.5, 0), (None, 9, 2)]
    assert observe(rows, 25) is None
    assert observe(rows, 50) == (2, True, True, 3, 0)
    assert observe([(None, 1, 1), (None, 2, 1)], 200) is None


def test_extrema_match_pair_enumeration():
    rng = Random(4096)
    for _ in range(40):
        rows = [
            (
                rng.choice([None, -1, -0.995, -0.95, -0.75]),
                rng.choice([None, 0, 0.1, 0.5, 1, 2.5]),
                rng.choice([None, 0, 1, 2, 230, 231]),
            )
            for _ in range(14)
        ]
        anchor = min((e for e, _, _ in rows if e is not None), default=0)
        for window in WINDOWS:
            selected = [
                (g, s)
                for e, g, s in rows
                if e is not None and g is not None and (e - anchor) * 1000 <= window + 1e-9
            ]
            result = observe(rows, window)
            if len(selected) < 2:
                assert result is None
                continue
            n, positive, crosses, any_count, same_count = result
            assert n == len(selected)
            assert positive == any(g >= 0.1 for g, _ in selected)
            assert crosses == (positive and any(g < 0.1 for g, _ in selected))
            for j, threshold in enumerate(SPREADS):
                hits = [
                    (s, t)
                    for (g, s), (h, t) in combinations(selected, 2)
                    if abs(g - h) + 1e-12 >= threshold
                ]
                assert (any_count > j) == bool(hits)
                assert (same_count > j) == any(s == t and s and 1 <= s <= 230 for s, t in hits)


def test_one_vote_per_family_and_input_order_independence():
    rows = [
        ("Si1", -2, 0, 1),
        ("Si1", -2, 1, 2),
        ("Ge1", -2, 0.1, 1),
        ("Ge1", -2, 1, 1),
        ("Sn1", -2, 0, 1),
        ("Sn1", -2, 0, 1),
        ("Sn1", -2, 0, 1),
        ("C1", -1, 2, 1),
    ]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE material(composition, formation, gap, sg)")
        for ordered in (rows, rows[::-1]):
            db.execute("DELETE FROM material")
            db.executemany("INSERT INTO material VALUES (?,?,?,?)", ordered)
            counts, n, families = scan(db, {"Si1", "Sn1"}, [0])
            assert (n, families) == (8, 4)
            table = strata(counts[0], 0.5, False, True)
            row = summarize(table, 1)
            assert row["element_only_pp"] == -100
            assert row["linked_total"] == 2 and row["linked_retained"] == 1
            assert row["matched_difference_pp"] == -100
            assert len(strata(counts[0], 0.5, True, True)) == 1
            assert summarize(table, 2)["matched_difference_pp"] is None


def test_weighting_distinguishes_loss_of_support_from_reweighting():
    # Three strata within one element bin. Only the first two have both cohorts.
    cells = {
        (2, 2): Counter(linked=2, linked_events=1, unlinked=8, unlinked_events=2),
        (2, 3): Counter(linked=4, linked_events=4, unlinked=1, unlinked_events=1),
        (2, 6): Counter(linked=4, linked_events=0),
    }
    r = summarize(cells, 1)
    assert r["element_only_pp"] == pytest.approx(100 * (5 / 10 - 3 / 9))
    assert r["retained_element_only_pp"] == pytest.approx(100 * (5 / 6 - 3 / 9))
    assert r["matched_difference_pp"] == pytest.approx(100 * (10 * 0.25 / 15))
    assert r["shared_strata"] == 2
    assert summarize(cells, 2)["matched_difference_pp"] == 25
    with pytest.raises(ValueError):
        summarize(cells, 0)


def test_empty_support_is_blank_in_csv():
    out = io.StringIO()
    write_csv(out, report({50: Counter()}, [0.5]))
    rows = list(csv.DictReader(io.StringIO(out.getvalue())))
    assert len(rows) == 4
    assert all(r["matched_difference_pp"] == "" and r["shared_strata"] == "0" for r in rows)


def test_reconcile_rejects_mismatch():
    from research.checkpoints import frozen

    study = frozen("family_study")
    with pytest.raises(ValueError, match="Different PBE population"):
        reconcile({}, 1, 1, study)
    with pytest.raises(ValueError, match="Different all"):
        reconcile({50: Counter()}, 5777914, 3258894, study)

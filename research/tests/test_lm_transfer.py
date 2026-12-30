"""Independent rank, tie, calibration and resume tests using deterministic test vectors."""

import csv
from io import StringIO
from itertools import combinations, count, islice

import numpy as np
import pytest
from sklearn.metrics import average_precision_score
from research.lm_transfer import HEADER, checkpoint
from research.lm_transfer_report import Ranking, fit, intervals, parse, select, summarize
from research.screening_data import fold


def test_exhaustive_tie_policy():
    y = np.array([1, 0, 1, 1, 1, 0, 0, 0, 0, 0])
    score = np.array([2, 2, 2, 2, 3, 1, 1, 1, 1, 0])
    ap, reviews = Ranking(y, score).evaluate(np.ones(10, dtype=int), [10, 30, 50, 100])
    assert ap == pytest.approx(average_precision_score(y, score))
    assert reviews["10"]["precision"] == 1.0
    # Average over all possible choices at the boundary.
    possibilities = [(1 + sum(y[i] for i in chosen)) / 3 for chosen in combinations(range(4), 2)]
    assert reviews["30"]["precision"] == pytest.approx(np.mean(possibilities))
    assert reviews["50"]["recall"] == reviews["100"]["recall"] == 1.0
    assert reviews["100"]["precision"] == 0.4


def test_weighted_ap_and_pairing():
    rng = np.random.default_rng(617)
    y = rng.integers(2, size=300)
    s = rng.integers(20, size=300)
    w = rng.integers(3, size=300)
    rank = Ranking(y, s)
    ap, _ = rank.evaluate(w)
    assert ap == pytest.approx(average_precision_score(y, s, sample_weight=w))
    ci = intervals(y, [rank] * 4, 100)
    for comparison in ci["comparisons"].values():
        assert comparison == {"ap": [0.0, 0.0], "precision10": [0.0, 0.0]}


def test_no_outcome_leakage_in_calibration():
    rng = np.random.default_rng(91)
    x = rng.normal(size=(420, 3))
    y = rng.integers(2, size=420)
    score, p, config = fit(y[:200], x[:200], x[200:])
    changed = y.copy()
    changed[200:] = 1 - changed[200:]
    alternate = summarize(changed, x, split=200, repeats=10)
    assert np.allclose(x[200:].T, score[:3])
    assert ((p > 0) & (p < 1)).all()
    for key, values in alternate["models"].items():
        assert values["calibration"] == config[key]
        assert sum(b["n"] for b in values["reliability"]) == 220


def test_incomplete_result(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text("id,formula\n")
    with pytest.raises(ValueError, match="test count"):
        select(path, 900)
    with pytest.raises(ValueError, match="Incomplete"):
        select(path, 2048)
    with pytest.raises(ValueError, match="Wrong score columns"):
        parse(path.read_bytes())


@pytest.fixture(scope="module")
def sample():
    rows = []
    for group, part, size in ((1, "calibration", 2048), (0, "test", 8192)):
        ids = (i for i in count() if fold(f"system-{i}") == group)
        for i in islice(ids, size):
            rows.append((f"id{i}", f"system-{i}", 1, i, "AB", 14, i % 2, part))
    return rows


def synthetic_csv(rows):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows((*row, 1.5, -0.25, 0.125) for row in rows)
    return stream.getvalue().encode()


@pytest.mark.parametrize("initial", [None, 0, 16, 32])
def test_checkpoint_byte_identical_resume(tmp_path, sample, initial):
    rows = sample[:32]
    path = tmp_path / "synthetic.csv"
    if initial is not None:
        path.write_bytes(synthetic_csv(rows[:initial]))
    with path.open("a+", encoding="utf8", newline="") as stream:
        done, writer = checkpoint(stream, rows)
        assert done == (initial or 0)
        writer.writerows((*row, 1.5, -0.25, 0.125) for row in rows[done:])
    assert path.read_bytes() == synthetic_csv(rows)


def test_failed_resume_never_appends(tmp_path, sample):
    path = tmp_path / "synthetic.csv"
    rows = sample[:16]
    complete = synthetic_csv(rows)
    for broken in (
        complete[:-2],  # Final number is still a valid float after truncation.
        complete.replace(b"target", b"wrong", 1),
        complete.replace(rows[0][0].encode(), b"wrong", 1),
        complete.replace(b",calibration,", b",test,", 1),
        complete.replace(b",1.5,", b',"1.5,', 1),
        complete.replace(b"1.5", b"NaN", 1),
        complete.replace(b"1.5", b"-inf", 1),
        complete.replace(b",0.125", b"", 1),
        synthetic_csv(rows[:15]),
        synthetic_csv(sample[:17]),
    ):
        path.write_bytes(broken)
        with path.open("a+", encoding="utf8", newline="") as stream:
            with pytest.raises(ValueError):
                checkpoint(stream, rows)
        assert path.read_bytes() == broken


@pytest.mark.parametrize(
    ("completed", "largest"),
    [(2048, 2048), (4095, 2048), (4096, 4096), (8191, 4096), (8192, 8192)],
)
def test_largest_complete_tier_only(tmp_path, sample, completed, largest):
    path = tmp_path / "synthetic.csv"
    raw = synthetic_csv(sample[: 2048 + completed])
    path.write_bytes(raw)
    expected = synthetic_csv(sample[: 2048 + largest])
    assert select(path) == select(path, largest) == expected
    assert len(parse(expected)[0]) == 2048 + largest
    for other in {2048, 4096, 8192} - {largest}:
        with pytest.raises(ValueError, match="Largest complete"):
            select(path, other)
    assert path.read_bytes() == raw


def test_incomplete_or_excess_rows(tmp_path, sample):
    path = tmp_path / "synthetic.csv"
    lowest = synthetic_csv(sample[:4096])
    path.write_bytes(lowest[:-2])
    with pytest.raises(ValueError, match="Incomplete"):
        select(path)
    with pytest.raises(ValueError, match="Incomplete"):
        parse(lowest[:-2])
    # The interrupted final line cannot promote this snapshot to the 4,096 tier.
    path.write_bytes(synthetic_csv(sample[:6144])[:-2])
    assert select(path) == lowest
    path.write_bytes(synthetic_csv(sample + sample[:1]))
    with pytest.raises(ValueError, match="Unexpected rows"):
        select(path)

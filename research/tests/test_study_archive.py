"""Offline regressions for archive integrity and the independent shortlist audit."""

import csv
import hashlib

import pytest

from research.tests import check_study_archive as audit


def test_reject_zip_before_opening_or_extracting(tmp_path):
    def fetch(name, size):
        assert (name, size) == (audit.ARCHIVE, audit.SIZE)
        return bytes(size)

    with pytest.raises(ValueError, match="Bad part"):
        audit.check(fetch)
    with pytest.raises(FileNotFoundError, match="Offline part missing"):
        audit.check(audit.source(tmp_path, audit.REVISION, True))


@pytest.mark.parametrize("size", ["0.5B", "1.5B"])
def test_verify_rank_and_identity_below_review_cutoff(size):
    path = audit.MODELS / size / "test.csv"
    with path.open(newline="") as stream:
        records = [
            dict(
                id=row["id"],
                system=row["system"],
                target=int(row["target"]),
                archived_score=float(row["ngram"]),
                replay_score=float(row["ngram"]),
                selection="unchanged",
            )
            for row in csv.DictReader(stream)
        ]
    ordered = sorted(records, key=lambda row: row["replay_score"], reverse=True)
    for i, row in enumerate(ordered, 1):
        row["archived_rank"] = row["replay_rank"] = i
    report = dict(
        test_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        size=size,
        failed_predictors=[],
        predictors={"ngram": dict(records=records, changed_budgets=[])},
    )
    audit.control(report, size)
    last = ordered[-1]
    for key, wrong in [("replay_rank", 1), ("id", "wrong"), ("replay_score", float("nan"))]:
        value = last[key]
        last[key] = wrong
        with pytest.raises(ValueError, match="rank 2048"):
            audit.control(report, size)
        last[key] = value

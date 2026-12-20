"""Check all reported fit dates, label cutoffs and same-budget reference ranks."""

from datetime import date, timedelta
from itertools import product
import json
from pathlib import Path

from research.alexandria import digest
from research.secom_release import calendar, METHODS, ROOT
from research.sources import ATLAS


def check_feedback():
    labels, days = calendar()
    source = json.loads((ATLAS / "secom.json").read_bytes())
    feedback = json.loads((ATLAS / "secom_feedback.json").read_bytes())
    if (
        feedback["source"] != digest(ROOT / "secom.zip")
        or feedback["code"] != digest(Path(__file__).with_name("secom_feedback.py"))
        or feedback["model_code"] != digest(Path(__file__).with_name("yield_study.py"))
        or feedback["methods"] != METHODS
    ):
        raise ValueError("Changed delay experiment")
    future = sorted(days)[35:]
    dates = {}
    for day in future:
        fold = next(f for f in source["folds"] if f["start"] <= day <= f["end"])
        iso = date.fromisoformat(day).isocalendar()[:2]
        dates[day] = (
            fold,
            next(v for v in future if date.fromisoformat(v).isocalendar()[:2] == iso),
        )
    history = sorted(labels.values())
    seen = set()
    intervals = set()
    expected = list(product(["window", "week", "day"], [0, 28, 14], [0, 1, 3, 7, 14, 28]))
    for (cadence, span, delay), profile in zip(expected, feedback["profiles"], strict=True):
        if (cadence, span, delay) != (profile["cadence"], profile["span"], profile["delay"]):
            raise ValueError("Missing policy")
        for d, anchor, index in zip(future, profile["anchors"], profile["rows"], strict=True):
            seen.add(index)
            day, first, last, n, fails, orders = feedback["runs"][index]
            fold, monday = dates[d]
            if day != d or anchor != {"window": fold["start"], "week": monday, "day": d}[cadence]:
                raise ValueError("Changed fit schedule")
            end = date.fromisoformat(anchor) - timedelta(days=delay)
            lower = (end - timedelta(days=span)).isoformat() if span else history[0][0]
            upper = end.isoformat()
            train = [(s, y) for s, y in history if lower <= s < upper]
            if (first, last, n, fails) != (
                train[0][0],
                train[-1][0],
                len(train),
                sum(y for _, y in train),
            ):
                raise ValueError("Unavailable labels entered the fit")
            intervals.add((first, last))
            for method, ids in zip(METHODS, orders, strict=True):
                if sorted(ids) != days[d]:
                    raise ValueError("Daily cohort mismatch")
                if cadence == "window" and span == 0 and delay == 0:
                    frozen = sorted(
                        ((-score, i) for i, _, score in fold["ranked"][method] if labels[i][0] == d)
                    )
                    if [i for _, i in frozen] != ids:
                        raise ValueError("No-delay control differs from frozen scores")
    if seen != set(range(len(feedback["runs"]))) or len(intervals) != feedback["fits"]:
        raise ValueError("Unused rank records")

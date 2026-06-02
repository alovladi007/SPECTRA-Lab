"""Unit tests for the predictive-maintenance failure estimator (Phase 2).

predicted_failure_date / failure_probability used to be only ever whatever a
client wrote — nothing computed them. These tests pin the new estimator's
real behavior: probability that rises with deterioration, a date that comes
from a degradation trend or the MTBF envelope, and an honest None when
there's no signal. The module is pure (no DB/Celery), so no fixtures needed.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.routers.pdm_predictor import FAILURE_SCORE_FLOOR, compute_failure_prediction

NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)


def test_probability_increases_as_health_falls():
    probs = [compute_failure_prediction(hs, 1000.0, NOW, NOW)[1] for hs in (95, 70, 40, 10)]
    assert probs == sorted(probs)  # monotonically non-decreasing as health drops
    assert probs[0] < 0.1 and probs[-1] > 0.8
    # Not the old constant — varies with input.
    assert len(set(probs)) == 4


def test_survival_term_grows_with_time_since_maintenance():
    p_fresh = compute_failure_prediction(80.0, 1000.0, NOW, NOW)[1]
    p_old = compute_failure_prediction(80.0, 1000.0, NOW - timedelta(days=200), NOW)[1]
    assert p_old > p_fresh
    assert 0.0 <= p_fresh <= 1.0 and 0.0 <= p_old <= 1.0


def test_mtbf_envelope_date_shrinks_with_health():
    d_high = compute_failure_prediction(90.0, 1000.0, NOW, NOW)[0]
    d_low = compute_failure_prediction(45.0, 1000.0, NOW, NOW)[0]
    assert d_high is not None and d_low is not None
    assert d_high > d_low > NOW  # healthier → failure projected further out


def test_trend_extrapolates_to_failure_floor():
    # ~1 point/day decline; from 52 it should hit the floor (30) in ~22 days.
    history = [
        (NOW - timedelta(days=40), 90.0),
        (NOW - timedelta(days=20), 70.0),
        (NOW - timedelta(days=1), 52.0),
    ]
    date, prob = compute_failure_prediction(52.0, None, NOW, NOW, history=history)
    assert date is not None
    days_out = (date - NOW).total_seconds() / 86400.0
    assert 15 < days_out < 30  # ≈ (52 - 30) / 1 pt/day
    assert 0.0 < prob < 1.0


def test_improving_history_gives_no_failure_date():
    history = [(NOW - timedelta(days=20), 40.0), (NOW - timedelta(days=1), 80.0)]
    date, _ = compute_failure_prediction(80.0, None, NOW, NOW, history=history)
    assert date is None  # slope >= 0 → not degrading


def test_no_signal_is_honest_none_for_date():
    # No MTBF, no history → can't project a date, but probability still derives
    # from the current health score (not fabricated, not omitted).
    date, prob = compute_failure_prediction(60.0, None, NOW, NOW, history=None)
    assert date is None
    assert prob == 0.4  # (100 - 60) / 100


def test_missing_health_returns_none_none():
    assert compute_failure_prediction(None, 1000.0, NOW, NOW) == (None, None)


def test_floor_is_sane():
    assert 0 < FAILURE_SCORE_FLOOR < 100

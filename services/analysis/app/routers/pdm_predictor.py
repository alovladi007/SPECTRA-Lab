"""Predictive-maintenance failure estimator.

Pure functions (no DB / Celery / framework imports) so they can be unit-tested
in isolation and reused. Replaces the previous behaviour where
predicted_failure_date / failure_probability were only ever whatever a client
wrote — nothing in the service computed them.

The estimate is grounded in standard reliability math, not hardcoded:

  failure_probability — the union of two independent risk signals:
    * health-based:  (100 - health_score) / 100   (low score = risky now)
    * reliability survival:  1 - exp(-t / MTBF)    (exponential model over the
      hours elapsed since the reference date)
    combined as 1 - (1 - p_health)(1 - p_survival).

  predicted_failure_date — now + Remaining Useful Life (RUL):
    * from a degradation TREND when history shows a clear decline (linear-fit
      health vs time, extrapolated to the failure-score floor), else
    * from the MTBF envelope (health 100→floor consumed over one MTBF).
    None when there's no timescale to project from — honest, not fabricated.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import List, Optional, Sequence, Tuple

# Health score at/below which equipment is treated as failed for RUL projection.
FAILURE_SCORE_FLOOR = 30.0


def _rul_hours_from_trend(
    history: Optional[Sequence[Tuple[datetime, float]]],
    now: datetime,
) -> Optional[float]:
    """Remaining-useful-life hours from an ordinary-least-squares fit of
    historical health scores vs time, extrapolated to FAILURE_SCORE_FLOOR.

    Returns None when there's no history, fewer than 2 usable points, no
    decline (slope >= 0), or the projected crossing isn't in the future.
    """
    if not history:
        return None
    xs: List[float] = []
    ys: List[float] = []
    for ts, score in history:
        if ts is None or score is None:
            continue
        xs.append((ts - now).total_seconds() / 3600.0)  # hours relative to now
        ys.append(float(score))
    n = len(xs)
    if n < 2:
        return None

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return None
    slope = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(n)) / denom
    if slope >= 0:
        return None  # flat or improving — no failure projection
    intercept = mean_y - slope * mean_x
    # Solve slope*x + intercept = floor for x (hours from now).
    x_fail = (FAILURE_SCORE_FLOOR - intercept) / slope
    return x_fail if x_fail > 0 else None


def compute_failure_prediction(
    health_score: Optional[float],
    mtbf_hours: Optional[float],
    reference_date: Optional[datetime],
    now: datetime,
    history: Optional[Sequence[Tuple[datetime, float]]] = None,
) -> Tuple[Optional[datetime], Optional[float]]:
    """Return ``(predicted_failure_date, failure_probability)``.

    `reference_date` is the start of the current service interval — the last
    maintenance date, or the record's creation time. `history` is an optional
    chronological list of ``(timestamp, health_score)`` for the same equipment.
    """
    if health_score is None:
        return None, None

    health_score = float(health_score)

    # --- failure_probability (always computable from health alone) ---
    p_health = _clamp((100.0 - health_score) / 100.0)
    p_survival = 0.0
    if mtbf_hours and mtbf_hours > 0 and reference_date is not None:
        t_hours = max(0.0, (now - reference_date).total_seconds() / 3600.0)
        p_survival = 1.0 - math.exp(-t_hours / float(mtbf_hours))
    failure_probability = _clamp(1.0 - (1.0 - p_health) * (1.0 - p_survival))

    # --- predicted_failure_date (needs a timescale: trend or MTBF) ---
    predicted_failure_date: Optional[datetime] = None
    rul_trend = _rul_hours_from_trend(history, now)
    if rul_trend is not None:
        predicted_failure_date = now + timedelta(hours=rul_trend)
    elif mtbf_hours and mtbf_hours > 0:
        span = 100.0 - FAILURE_SCORE_FLOOR
        remaining_frac = _clamp((health_score - FAILURE_SCORE_FLOOR) / span)
        predicted_failure_date = now + timedelta(hours=remaining_frac * float(mtbf_hours))

    return predicted_failure_date, failure_probability


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return min(max(x, lo), hi)

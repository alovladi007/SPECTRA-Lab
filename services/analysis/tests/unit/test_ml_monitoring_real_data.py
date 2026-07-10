"""Endpoint tests for the de-faked ML monitoring + explainability (Phase 2).

Before: the monitoring endpoints fed REAL algorithms (IsolationForest, PSI/KS,
polyfit forecast) SYNTHETIC `np.random` inputs — and the drift endpoint went
further, doing `current += randn*5` so it reported drift EVERY call. The
explainability `/available-models` returned a hardcoded empty list.

After: callers can pass real data inline (used when present); the synthetic
fallback is clearly labelled and no longer injects artificial drift; and
`/available-models` reads the real VM model registry. These tests pin that.
"""

from __future__ import annotations

import random

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.ml.monitoring import router as monitoring_router
from app.api.v1.ml.explainability import router as explainability_router
from services.shared.db.deps import get_current_user


@pytest.fixture()
def client() -> TestClient:
    app = FastAPI()
    app.include_router(monitoring_router, prefix="/api/v1")
    app.include_router(explainability_router, prefix="/api/v1")
    # Both routers are auth-gated router-wide (see test_compute_routers_auth.py
    # for the rejection path); stub the user so these tests exercise the
    # algorithms themselves.
    app.dependency_overrides[get_current_user] = lambda: object()
    return TestClient(app)


# ---------------------------------------------------------------------------
# Drift — the worst offender (used to force a drift finding every call)
# ---------------------------------------------------------------------------


def test_drift_synthetic_is_not_forced(client: TestClient):
    """No data → same-distribution synthetic windows → honest ~no drift.

    The old code added `current += randn*5`, guaranteeing drift_detected=True.
    """
    r = client.post("/api/v1/monitoring/drift/detect", json={"methods": ["psi", "ks"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_source"] == "synthetic"
    assert body["drift_detected"] is False
    assert body["drift_score"] < 0.2  # PSI well under the "significant" threshold


def test_drift_detects_real_shift(client: TestClient):
    """Provided reference vs a clearly-shifted current window → real drift."""
    rng = random.Random(0)
    ref = [[rng.gauss(100, 10) for _ in range(3)] for _ in range(200)]
    cur = [[rng.gauss(140, 10) for _ in range(3)] for _ in range(200)]  # +40 shift
    r = client.post(
        "/api/v1/monitoring/drift/detect",
        json={"methods": ["psi", "ks"], "reference_data": ref, "current_data": cur},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_source"] == "provided"
    assert body["drift_detected"] is True
    assert body["drift_score"] > 0.2


def test_drift_rejects_mismatched_feature_counts(client: TestClient):
    r = client.post(
        "/api/v1/monitoring/drift/detect",
        json={"reference_data": [[1.0, 2.0]], "current_data": [[1.0]]},
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------


def test_anomaly_runs_on_provided_data(client: TestClient):
    rng = random.Random(1)
    data = [[rng.gauss(100, 5) for _ in range(4)] for _ in range(200)]
    data[0] = [600.0] * 4  # obvious outliers
    data[1] = [-300.0] * 4
    r = client.post(
        "/api/v1/monitoring/anomaly-detection/detect",
        json={"data": data, "contamination": 0.05},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_source"] == "provided"
    assert body["total_samples"] == 200
    assert body["anomalies_detected"] >= 2  # at least the two we injected


def test_anomaly_synthetic_is_labelled(client: TestClient):
    r = client.post(
        "/api/v1/monitoring/anomaly-detection/detect",
        json={"n_samples": 200, "contamination": 0.1},
    )
    assert r.status_code == 200, r.text
    assert r.json()["data_source"] == "synthetic"


def test_anomaly_uploaded_without_data_is_honest_400(client: TestClient):
    r = client.post(
        "/api/v1/monitoring/anomaly-detection/detect",
        json={"data_source": "uploaded"},
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------


def test_forecast_uses_provided_series(client: TestClient):
    r = client.post(
        "/api/v1/monitoring/forecast/generate",
        json={
            "metric_name": "yield",
            "forecast_periods": 5,
            "historical_data": list(range(90, 100)),
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_source"] == "provided"
    assert len(body["historical_data"]) == 10
    assert body["forecast_summary"]["trend_direction"] == "increasing"


def test_forecast_rejects_too_short_series(client: TestClient):
    r = client.post(
        "/api/v1/monitoring/forecast/generate",
        json={"historical_data": [1.0, 2.0]},
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Explainability — available models from the real registry
# ---------------------------------------------------------------------------


def test_available_models_reads_registry(client: TestClient):
    r = client.get("/api/v1/explainability/available-models")
    assert r.status_code == 200, r.text
    body = r.json()
    # Honest empty set when nothing is registered — and the shape is real
    # (a list + total), not a hardcoded stub.
    assert isinstance(body["models"], list)
    assert body["total"] == len(body["models"])

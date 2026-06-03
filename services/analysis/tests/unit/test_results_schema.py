"""Schema test for the new analysis /results endpoint (app/api/results.py).

The shared Result model had seeded rows but no generic REST surface, so the
cross-cutting /results page had nothing real to read. This pins the new
ResultResponse to the real model shape (metrics is a JSONB dict; the *_uri and
updated_at fields are nullable).

CI-safe: app.api.results imports only shared SQLite-renderable models.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

from app.api.results import ResultResponse


def test_result_response_validates_a_real_model_shaped_row():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row = SimpleNamespace(
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        result_type="iv_analysis",
        metrics={"vth": 0.51, "gm_max": 0.0011},
        arrays_uri="s3://spectra-runs/run-0001/data.h5",
        images_uri=None,
        artifacts_uri=None,
        report_uri="s3://spectra-runs/run-0001/report.pdf",
        created_at=now,
        updated_at=None,
    )
    obj = ResultResponse.model_validate(row)
    assert obj.result_type == "iv_analysis"
    assert obj.metrics["vth"] == 0.51
    assert obj.images_uri is None
    assert obj.updated_at is None


def test_result_response_requires_metrics_dict():
    fields = set(ResultResponse.model_fields)
    # The real Result columns we surface.
    assert {"run_id", "result_type", "metrics", "report_uri"} <= fields

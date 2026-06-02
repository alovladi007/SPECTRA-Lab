"""Regression test for the runs API schema/model drift (GET/POST /runs 500).

`RunResponse` referenced `operator_id` / `parameters` / `error_message`, none of
which exist on the `Run` model (services/shared/db/models.py: the runs table
tracks the creator as `created_by` and has no parameters/error_message column).
Every GET/POST /api/v1/runs therefore 500'd with a ResponseValidationError.
This pins the response schema to the real model shape.

CI-safe: `app.api.runs` pulls only shared (SQLite-renderable) models — no
analysis JSONB models — so importing it doesn't register postgres-only tables on
the shared metadata that the SQLite create_all tests rely on.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

from app.api.runs import RunResponse


def test_run_response_has_no_phantom_fields():
    fields = set(RunResponse.model_fields)
    assert "created_by" in fields  # the real Run column
    for phantom in ("operator_id", "parameters", "error_message"):
        assert phantom not in fields, f"{phantom} drifted back into RunResponse"


def test_run_response_validates_a_real_model_shaped_row():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row = SimpleNamespace(
        instrument_id=uuid.uuid4(),
        sample_id=None,
        recipe_id=None,
        method="iv_sweep",
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        status="succeeded",
        created_by=uuid.uuid4(),
        started_at=None,
        finished_at=None,
        blocked_reason=None,
        log_uri="s3://spectra-runs/run-0001/log.txt",
        created_at=now,
        updated_at=now,
    )
    obj = RunResponse.model_validate(row)
    assert str(obj.created_by) == str(row.created_by)
    assert obj.method == "iv_sweep"
    assert obj.status.value == "succeeded"

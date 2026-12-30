"""CVD point provenance and reporting window tests without device services."""

from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from app.routers.cvd_spc import (
    checked_recipe,
    matching_points,
    matching_series,
    matching_series_for_run,
    point_view,
    series_values,
    series_view,
)
from app.schemas.cvd import (
    CVDSPCPointCreate,
    CVDSPCPointSchema,
    CVDSPCSeriesCreate,
    CVDSPCSeriesSchema,
)


def make_series():
    org = uuid4()
    data = CVDSPCSeriesCreate(metric_name="stress", center_line=0, org_id=uuid4(), lsl=0)
    return SimpleNamespace(
        **series_values(data, org),
        id=uuid4(),
        created_at=datetime.now(timezone.utc),
        updated_at=None,
        cp=1.0,
        cpk=0.0,
    )


def test_series_empty_and_filtered_capability():
    series = make_series()
    row = CVDSPCSeriesSchema.model_validate(series_view(series))
    assert row.chart_type == "individual" and row.name == "stress"
    assert row.center_line == 0 and row.lsl == 0 and row.ucl is None
    assert row.cpk is None and row.cp is None
    assert series_view(series, 2, 1)["cpk"] == 0
    assert series_view(series, 2, 1, True)["cpk"] is None
    assert series_view(series, 2, 1, True)["violation_count"] == 1


def test_no_unsupported_chart_or_subgroup_assumptions():
    with pytest.raises(ValidationError):
        CVDSPCSeriesCreate(metric_name="stress", chart_type="ewma")
    with pytest.raises(ValidationError):
        CVDSPCPointCreate(
            series_id=uuid4(), value=2, timestamp=datetime.now(timezone.utc), subgroup_id="a"
        )
    with pytest.raises(HTTPException):
        series_values(CVDSPCSeriesCreate(metric_name="x", ucl=0, lcl=0), uuid4())


def test_point_time_and_zero():
    point = SimpleNamespace(
        id=uuid4(),
        series_id=uuid4(),
        cvd_run_id=None,
        ts=datetime.now(timezone.utc),
        value=0.0,
        violation=False,
        violation_rules=None,
    )
    data = CVDSPCPointSchema.model_validate(point_view(point))
    assert data.value == 0 and not data.out_of_control and data.timestamp == point.ts
    assert data.created_at is None and data.run_id is None and not data.violation_rules


def test_series_matches_run_identity():
    series = make_series()
    run = SimpleNamespace(org_id=series.org_id, instrument_id=uuid4(), process_mode_id=uuid4())
    assert matching_series_for_run(series, run)
    for field in ("process_mode_id", "instrument_id", "org_id"):
        setattr(series, field, uuid4())
        assert not matching_series_for_run(series, run)
        setattr(series, field, getattr(run, field))
        assert matching_series_for_run(series, run)


def test_windows_join_through_run():
    org, recipe, series = uuid4(), uuid4(), uuid4()
    for stmt in (matching_series(org, recipe=recipe), matching_points(org, series, recipe, 5)):
        pg = stmt.compile(dialect=postgresql.dialect())
        sql = str(pg)
        assert "cvd_runs.cvd_recipe_id =" in sql
        assert "cvd_runs.organization_id =" in sql and "cvd_spc_points.organization_id =" in sql
        assert recipe in pg.params.values()
    assert checked_recipe(None, recipe) == recipe
    assert checked_recipe(recipe, None) == recipe
    with pytest.raises(HTTPException):
        checked_recipe(recipe, uuid4())

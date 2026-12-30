"""Contract checks for read-only reporting on the migrated CVD schema."""

from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException
import pytest
from sqlalchemy.dialects import postgresql

from app.routers.cvd_overview import readings, overview_row, summarize, validate
from app.schemas.cvd import CVDAnalyticsRequest


def sample(number, source="submitted", film="AlN"):
    t = datetime(2025, 6, 4, 10, 3, tzinfo=timezone.utc)
    result_id = uuid4()
    return dict(
        run_id=uuid4(),
        status="succeeded",
        created_at=t,
        instrument_id=uuid4(),
        cvd_recipe_id=uuid4(),
        recipe="contract",
        result_id=result_id,
        recorded_at=t,
        film_material=film,
        origin={"result_id": str(result_id), "source": source},
        thickness=number,
        stress=0,
        adhesion=None,
        uniformity=None,
    )


def request(**changes):
    fields = dict(
        metric="thickness",
        org_id=uuid4(),
        start_date="2025-06-01T00:00:00Z",
        end_date="2025-06-15T00:00:00Z",
        time_bin="1w",
    )
    return CVDAnalyticsRequest(**{**fields, **changes})


def test_project_tenant_on_all_three_tables():
    org = uuid4()
    stmt = readings(org).compile(dialect=postgresql.dialect())
    sql = str(stmt)
    for table in ("cvd_runs", "cvd_results", "cvd_recipes"):
        assert f"{table}.organization_id =" in sql
    assert list(stmt.params.values()).count(org) == 3
    assert "thickness_map" not in sql and "vm_predictions" not in sql


def test_absent_and_inconsistent_results():
    row = sample(float("nan"))
    row["origin"]["result_id"] = str(uuid4())
    assert overview_row(row).source == "unspecified"
    assert overview_row(row).stress == 0
    assert overview_row(row).thickness is None
    row["result_id"] = None
    assert overview_row(row).source is None


def test_separate_simulations_and_films():
    rows = [sample(1), sample(5), sample(90, "simulated"), sample(72, film="TiN"), sample(None)]
    report = summarize(request(), rows)
    assert report.summary["total_count"] == 4 and "mean" not in report.summary
    assert len(report.data) == 3
    assert {point["value"] for point in report.data} == {3, 90, 72}
    assert all(point["timestamp"] == "2025-06-02T00:00:00+00:00" for point in report.data)


@pytest.mark.parametrize(
    "method,expected", [("min", 0), ("max", 6), ("median", 0), ("mean", 2), ("std", 8**0.5)]
)
def test_aggregates(method, expected):
    rows = [sample(0), sample(0), sample(6)]
    report = summarize(request(aggregation=method), rows)
    assert report.data[0]["value"] == pytest.approx(expected)
    assert report.data[0]["count"] == 3
    assert report.summary["mean"] == 2
    assert len(summarize(request(group_by=["instrument_id"]), rows).data) == 3
    assert len(summarize(request(time_bin=None), rows).data) == 3


@pytest.mark.parametrize(
    "invalid",
    [
        dict(metric="bad"),
        dict(group_by=["org_id"]),
        dict(time_bin="hour"),
        dict(aggregation="sum"),
        dict(end_date="1990-01-01T00:00:00Z"),
    ],
)
def test_invalid_request(invalid):
    with pytest.raises(HTTPException) as exc:
        validate(request(**invalid))
    assert exc.value.status_code == 400

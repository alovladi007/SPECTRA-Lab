"""Read only CVD reporting using the same run and result IDs as the detail views."""

from collections import defaultdict
from datetime import datetime, timezone
import math
from statistics import fmean, median, pstdev
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from db.deps import get_current_user, get_tenant_db
from db.models import User

from ..models.cvd import CVDRecipe, CVDResult, CVDRun
from ..schemas.cvd import CVDAnalyticsRequest, CVDAnalyticsResponse

router = APIRouter(prefix="/api/v1/cvd", tags=["CVD"])
RECENT = 100


class OverviewRun(BaseModel):
    run_id: UUID
    status: str
    created_at: datetime
    instrument_id: UUID
    cvd_recipe_id: UUID
    recipe: str | None
    result_id: UUID | None
    recorded_at: datetime | None
    film_material: str | None
    source: Literal["submitted", "simulated", "unspecified"] | None
    thickness: float | None
    stress: float | None
    adhesion: float | None
    uniformity: float | None


def readings(org):
    # Project only scalars. In particular, avoid fetching potentially large
    # thickness maps and never return raw run metadata to the browser.
    return (
        select(
            CVDRun.id.label("run_id"),
            CVDRun.status,
            CVDRun.created_at,
            CVDRun.instrument_id,
            CVDRun.cvd_recipe_id,
            CVDRecipe.name.label("recipe"),
            CVDRun.process_mode_id,
            CVDRun.custom_metadata["result_provenance"].label("origin"),
            CVDResult.id.label("result_id"),
            CVDResult.created_at.label("recorded_at"),
            CVDResult.film_material,
            CVDResult.thickness_mean_nm.label("thickness"),
            func.coalesce(CVDResult.stress_mpa, CVDResult.stress_mpa_mean).label("stress"),
            CVDResult.adhesion_score.label("adhesion"),
            CVDResult.thickness_uniformity_pct.label("uniformity"),
        )
        .select_from(CVDRun)
        .outerjoin(CVDResult, and_(CVDResult.cvd_run_id == CVDRun.id, CVDResult.org_id == org))
        .outerjoin(CVDRecipe, and_(CVDRecipe.id == CVDRun.cvd_recipe_id, CVDRecipe.org_id == org))
        .where(CVDRun.org_id == org)
    )


def source(row):
    if row["result_id"] is None:
        return None
    origin = row["origin"]
    if isinstance(origin, dict) and origin.get("result_id") == str(row["result_id"]):
        if origin.get("source") in ("submitted", "simulated"):
            return origin["source"]
    return "unspecified"


def overview_row(row):
    data = {key: row[key] for key in OverviewRun.model_fields if key != "source"}
    for key in ("thickness", "uniformity", "stress", "adhesion"):
        if data[key] is not None and not math.isfinite(data[key]):
            data[key] = None
    return OverviewRun(**data, source=source(row))


@router.get("/overview", response_model=list[OverviewRun])
def overview(db: Session = Depends(get_tenant_db), current_user: User = Depends(get_current_user)):
    """Latest run records, one optional result per run, restricted to this organization."""
    query = (
        readings(current_user.organization_id)
        .order_by(CVDRun.created_at.desc(), CVDRun.id)
        .limit(RECENT)
    )
    return [overview_row(row) for row in db.execute(query).mappings()]


REDUCE = {"mean": fmean, "min": min, "max": max, "std": pstdev, "median": median}
DIMENSIONS = {"instrument_id", "cvd_recipe_id", "process_mode_id"}
BINS = {None, "1h", "1d", "1w"}


def utc(value):
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def bucket(value, period):
    t = utc(value)
    if period is None:
        return t
    if period == "1h":
        return t.replace(minute=0, second=0, microsecond=0)
    t = t.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "1w":
        from datetime import timedelta

        t -= timedelta(days=t.weekday())
    return t


def validate(request):
    if request.metric not in ("thickness", "stress", "adhesion", "uniformity"):
        raise HTTPException(400, "Unsupported CVD metric")
    if request.aggregation not in REDUCE or request.time_bin not in BINS:
        raise HTTPException(400, "Unsupported reduction or interval")
    if not set(request.group_by or []).issubset(DIMENSIONS):
        raise HTTPException(400, "Unsupported grouping field")
    if utc(request.end_date) < utc(request.start_date):
        raise HTTPException(400, "Inverted recording interval")


def summarize(request, rows):
    """Bin by UTC result creation time and keep each source and film separate."""
    validate(request)
    keys = list(dict.fromkeys(["source", "film_material", *(request.group_by or [])]))
    groups = defaultdict(list)
    populations = defaultdict(list)
    for row in rows:
        value = row[request.metric]
        if value is None or not math.isfinite(value):
            continue
        data = dict(row, source=source(row))
        population = tuple(str(data[k]) for k in keys)
        populations[population].append(value)
        instant = bucket(row["recorded_at"], request.time_bin)
        index = None if request.time_bin else str(row["result_id"])
        groups[(instant, population, index)].append(value)
    series = []
    for (instant, population, index), values in sorted(groups.items()):
        series.append(
            {
                "timestamp": instant.isoformat(),
                **dict(zip(keys, population)),
                "value": REDUCE[request.aggregation](values),
                "count": len(values),
                **({"result_id": index} if index else {}),
            }
        )
    details = []
    for population, values in sorted(populations.items()):
        details.append(
            {
                **dict(zip(keys, population)),
                "total_count": len(values),
                "mean": fmean(values),
                "std": pstdev(values),
                "median": median(values),
                "min": min(values),
                "max": max(values),
            }
        )
    return CVDAnalyticsResponse(
        metric=request.metric,
        aggregation=request.aggregation,
        data=series[:1000],
        summary={
            **(details[0] if len(details) == 1 else {}),
            "total_count": sum(len(v) for v in populations.values()),
            "time_basis": "result.created_at UTC",
            "groups": details,
            "total_points": len(series),
            "truncated": len(series) > 1000,
        },
    )


def analytics(request: CVDAnalyticsRequest, db, organization_id):
    validate(request)
    # The caller cannot select a tenant via the historical org_id body field.
    query = readings(organization_id).where(
        CVDResult.created_at >= utc(request.start_date),
        CVDResult.created_at <= utc(request.end_date),
    )
    for key in DIMENSIONS:
        if identifier := getattr(request, key):
            query = query.where(getattr(CVDRun, key) == identifier)
    # Bound process memory without silently reducing a partial time window.
    rows = db.execute(query.limit(50001)).mappings().all()
    if len(rows) > 50000:
        raise HTTPException(
            422, "Narrow the recording interval or add filters to match at most 50,000 results."
        )
    return summarize(request, rows)

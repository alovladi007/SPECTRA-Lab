"""Organization-scoped individual observations on the existing CVD tables."""

from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import and_, func, select

from ..models.cvd import CVDRun, CVDSPCPoint, CVDSPCSeries


def point_view(point):
    rules = point.violation_rules
    return dict(
        id=point.id,
        series_id=point.series_id,
        run_id=point.cvd_run_id,
        timestamp=point.ts,
        value=point.value,
        out_of_control=point.violation,
        violation_rules=[r for r in rules if isinstance(r, str)] if isinstance(rules, list) else [],
    )


def series_view(row, total=0, violations=0, filtered=False):
    # There is no saved time window for the capability estimates. They cannot
    # be recomputed from control limits or applied to a different subset.
    return dict(
        id=row.id,
        name=row.name,
        metric_name=row.parameter,
        org_id=row.org_id,
        process_mode_id=row.process_mode_id,
        instrument_id=row.instrument_id,
        center_line=row.target,
        ucl=row.ucl,
        lcl=row.lcl,
        usl=row.usl,
        lsl=row.lsl,
        cp=row.cp if total and not filtered else None,
        cpk=row.cpk if total and not filtered else None,
        point_count=total,
        violation_count=violations,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def series_values(series, org):
    for lo, hi in [(series.lcl, series.ucl), (series.lsl, series.usl)]:
        if lo is not None and hi is not None and lo >= hi:
            raise HTTPException(422, "Lower limits must be below the matching upper limits")
    if not series.metric_name.strip() or (series.name is not None and not series.name.strip()):
        raise HTTPException(422, "A nonempty metric and series name are required")
    return dict(
        org_id=org,
        process_mode_id=series.process_mode_id,
        instrument_id=series.instrument_id,
        parameter=series.metric_name.strip(),
        name=(series.name or series.metric_name).strip(),
        target=series.center_line,
        ucl=series.ucl,
        lcl=series.lcl,
        usl=series.usl,
        lsl=series.lsl,
    )


def apply_recipe(query, org: UUID, recipe: UUID | None):
    if recipe is None:
        return query
    return query.join(
        CVDRun,
        and_(
            CVDRun.id == CVDSPCPoint.cvd_run_id,
            CVDRun.org_id == org,
            CVDRun.cvd_recipe_id == recipe,
        ),
    )


def matching_series(org, process_mode=None, metric=None, recipe=None):
    counts = select(
        CVDSPCPoint.series_id,
        func.count().label("total"),
        func.count().filter(CVDSPCPoint.violation.is_(True)).label("flagged"),
    ).where(CVDSPCPoint.org_id == org)
    counts = apply_recipe(counts, org, recipe).group_by(CVDSPCPoint.series_id).subquery()
    stmt = (
        select(CVDSPCSeries, func.coalesce(counts.c.total, 0), func.coalesce(counts.c.flagged, 0))
        .join(counts, counts.c.series_id == CVDSPCSeries.id, isouter=recipe is None)
        .where(CVDSPCSeries.org_id == org)
    )
    if process_mode is not None:
        stmt = stmt.where(CVDSPCSeries.process_mode_id == process_mode)
    if metric is not None:
        stmt = stmt.where(CVDSPCSeries.parameter == metric)
    return stmt.order_by(CVDSPCSeries.name, CVDSPCSeries.id)


def matching_points(org, series_id, recipe, limit):
    stmt = select(CVDSPCPoint).where(CVDSPCPoint.org_id == org, CVDSPCPoint.series_id == series_id)
    return (
        apply_recipe(stmt, org, recipe)
        .order_by(CVDSPCPoint.ts.desc(), CVDSPCPoint.id.desc())
        .limit(limit)
    )


def matching_series_for_run(series, run):
    return (
        series.org_id == run.org_id
        and (series.process_mode_id is None or series.process_mode_id == run.process_mode_id)
        and (series.instrument_id is None or series.instrument_id == run.instrument_id)
    )


def checked_recipe(cvd_recipe_id, recipe_id):
    if recipe_id and cvd_recipe_id and recipe_id != cvd_recipe_id:
        raise HTTPException(422, "Inconsistent recipe filters")
    return cvd_recipe_id or recipe_id


def require_series(db, org, series_id):
    series = db.scalar(
        select(CVDSPCSeries).where(CVDSPCSeries.id == series_id, CVDSPCSeries.org_id == org)
    )
    if series is None:
        raise HTTPException(404, "SPC series not found")
    return series

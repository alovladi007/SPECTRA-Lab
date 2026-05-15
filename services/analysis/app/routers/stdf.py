"""HTTP API for STDF (Standard Test Data Format) ingestion.

Closes the fab-data loop end-to-end: an engineer uploads an STDF
binary, gets yield + parametric Cpk + wafer-map summaries back in
one round-trip. Mirrors the SCPI-instrument HTTP triad (sweep /
measure / source) in shape: stateless endpoint, registry-style
auth gate, typed Pydantic response.

Endpoints
---------

POST /api/v1/stdf/imports
    multipart/form-data: file=<STDF binary, max 100 MB>
    → { import_id, filename, size_bytes, parse_duration_ms,
        yield_summary, parametric_summaries, wafer_map,
        unknown_record_count, warnings }
    Persists one stdf_imports row + N stdf_parametric_summaries rows
    in the same transaction. `import_id` is the durable handle.

GET /api/v1/stdf/imports?limit=&offset=&lot_id=
    → { items: [STDFImportSummaryItem], total, limit, offset }
    Paginated list of past imports for the caller's org. RLS-isolated.
    Newest-first; optional lot_id filter for "imports for lot X".

GET /api/v1/stdf/imports/{id}
    → full STDFImport payload (yield + parametrics + wafer map)
    404 covers both "doesn't exist" and "exists but not yours under
    RLS" — distinguishing leaks tenancy info.

GET /api/v1/stdf/trends/yield?part_typ=&lot_id=&since=&until=&limit=
    → { series: [{ import_id, lot_id, created_at, yield_pct, ... }], count }
    Yield trend chart — one point per upload, chronological ASC.

GET /api/v1/stdf/trends/parametric/{test_num}?part_typ=&...
    → { test_num, test_txt, units, series: [{ cpk, mean, std, ... }] }
    Cpk-drift chart for a single parametric test across recent
    uploads. Joins stdf_parametric_summaries → stdf_imports for
    import-level filter facets.

Why this set of endpoints
-------------------------
STDF is the binary format every modern ATE (Teradyne, Advantest, Cohu)
emits. The parser (#28) + summary (#29) modules turned STDF bytes into
typed metrics; the upload endpoint (#30) made them HTTP-accessible
but stateless. This PR adds persistence + history, so historical yield
trends + per-test Cpk drift become queryable per-org.

Failure modes
-------------
  400 — invalid STDF / empty file / missing FAR
  403 — caller not engineer-or-above (POST) or not authenticated (GET)
  404 — unknown import_id (or not visible under RLS)
  413 — uploaded file exceeds the 100 MB cap
  422 — bad query params or path UUID
  500 — unexpected server error
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from services.shared.db.deps import (
    get_current_user,
    get_db,
    require_engineer_or_above,
)
from services.shared.db.models import User

from ..io.loaders.stdf import (
    ParametricSummary,
    STDFParseError,
    UnknownRecord,
    WaferMap,
    YieldSummary,
    build_wafer_map,
    compute_parametric_summary,
    compute_yield_summary,
    parse_records,
)
from ..models.stdf import (
    STDFImport,
    STDFParametricSummary,
    stdf_import_to_full_payload,
)

logger = logging.getLogger(__name__)


# Cap upload size at 100 MB. Production wafer-level STDF files are
# typically 10-50 MB; 100 MB covers the long tail of large-die or
# heavy-parametric files without inviting memory abuse. Larger files
# need a streaming/job pattern (future PR).
_MAX_UPLOAD_BYTES = 100 * 1024 * 1024


# ---------------------------------------------------------------------------
# Pydantic response schemas — map the dataclass surface to JSON
# ---------------------------------------------------------------------------


class YieldSummaryPayload(BaseModel):
    """Wire form of YieldSummary."""

    total_dut: int
    passed: int
    failed: int
    yield_pct: float
    bin_counts: dict[int, int]
    lot_id: Optional[str]
    part_typ: Optional[str]
    tstr_typ: Optional[str]
    x_range: Optional[tuple[int, int]]
    y_range: Optional[tuple[int, int]]


class ParametricSummaryPayload(BaseModel):
    """Wire form of one ParametricSummary entry."""

    test_num: int
    test_txt: str
    units: str
    count: int
    invalid: int
    mean: float
    std: float
    min: float
    max: float
    p1: float
    p50: float
    p99: float
    lo_limit: Optional[float]
    hi_limit: Optional[float]
    cpk: Optional[float]
    out_of_limits: int


class WaferMapEntryPayload(BaseModel):
    x: int
    y: int
    hard_bin: int
    passed: bool
    part_id: str


class WaferMapPayload(BaseModel):
    """Wire form of WaferMap. `extent` is (x_min, x_max, y_min, y_max)."""

    extent: tuple[int, int, int, int]
    entry_count: int
    entries: List[WaferMapEntryPayload]


class STDFImportResponse(BaseModel):
    """Response of POST /api/v1/stdf/imports.

    `import_id` is the durable handle — GET /imports/{id} re-fetches
    the same data later. None only if persistence failed and the
    upload result is in-memory-only (rare; logged at WARN).

    `unknown_record_count` is the number of records the parser couldn't
    decode (PCR, HBR, SBR, ATR, ... — the long tail the parser
    intentionally doesn't model yet). Non-zero is a hint that the file
    has data the platform isn't yet extracting; warnings explain.

    `warnings` is free-text guidance for the operator — what was
    ingested vs skipped, any obvious data-quality issues.
    """

    import_id: Optional[str] = None
    filename: str
    size_bytes: int
    parse_duration_ms: float
    yield_summary: YieldSummaryPayload
    parametric_summaries: List[ParametricSummaryPayload]
    wafer_map: Optional[WaferMapPayload]
    unknown_record_count: int
    warnings: List[str]


class STDFImportSummaryItem(BaseModel):
    """One row in GET /imports — paginated list view.

    Excludes parametric summaries + wafer map (those come from
    GET /imports/{id}). Sized for at-a-glance "what's recent" UIs."""

    id: str
    filename: str
    size_bytes: int
    lot_id: Optional[str]
    part_typ: Optional[str]
    tstr_typ: Optional[str]
    total_dut: int
    passed: int
    failed: int
    yield_pct: float
    unknown_record_count: int
    created_at: Optional[str]


class STDFImportListResponse(BaseModel):
    """Paginated response of GET /imports."""

    items: List[STDFImportSummaryItem]
    total: int
    limit: int
    offset: int


# ---------------------------------------------------------------------------
# Trend response schemas — fab dashboards
# ---------------------------------------------------------------------------


class YieldTrendPoint(BaseModel):
    """One point in the yield trend series — represents one upload.

    Sized for charting: a few scalar fields per import, ordered by
    `created_at`. UIs render this as a line chart of yield_pct over
    time or a bar chart of pass/fail per lot."""

    import_id: str
    filename: str
    lot_id: Optional[str]
    part_typ: Optional[str]
    created_at: str  # ISO-8601 UTC
    total_dut: int
    passed: int
    failed: int
    yield_pct: float


class YieldTrendResponse(BaseModel):
    """Response of GET /trends/yield."""

    series: List[YieldTrendPoint]
    count: int


class ParametricTrendPoint(BaseModel):
    """One point in the parametric Cpk-drift series for a given test_num.

    Each point is one upload's summary for that test. Charting Cpk
    over time across recent imports is the workhorse SPC view —
    "is this test starting to drift?" is the question."""

    import_id: str
    lot_id: Optional[str]
    part_typ: Optional[str]
    created_at: str
    count: int
    mean: float
    std: float
    min: float
    max: float
    lo_limit: Optional[float]
    hi_limit: Optional[float]
    cpk: Optional[float]
    out_of_limits: int


class ParametricTrendResponse(BaseModel):
    """Response of GET /trends/parametric/{test_num}."""

    test_num: int
    test_txt: str  # first non-empty test_txt seen across the matched rows
    units: str  # first non-empty units seen
    series: List[ParametricTrendPoint]
    count: int


# ---------------------------------------------------------------------------
# Payload adapters — dataclass → Pydantic
# ---------------------------------------------------------------------------


def _yield_to_payload(ys: YieldSummary) -> YieldSummaryPayload:
    return YieldSummaryPayload(
        total_dut=ys.total_dut,
        passed=ys.passed,
        failed=ys.failed,
        yield_pct=ys.yield_pct,
        bin_counts=ys.bin_counts,
        lot_id=ys.lot_id,
        part_typ=ys.part_typ,
        tstr_typ=ys.tstr_typ,
        x_range=ys.x_range,
        y_range=ys.y_range,
    )


def _parametric_to_payload(ps: ParametricSummary) -> ParametricSummaryPayload:
    # JSON can't encode NaN or infinity. Coerce both to None on the
    # wire so consumers don't have to handle non-finite floats.
    def _finite(v: float) -> Optional[float]:
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return v

    return ParametricSummaryPayload(
        test_num=ps.test_num,
        test_txt=ps.test_txt,
        units=ps.units,
        count=ps.count,
        invalid=ps.invalid,
        mean=_finite(ps.mean) or 0.0,
        std=_finite(ps.std) or 0.0,
        min=_finite(ps.min) or 0.0,
        max=_finite(ps.max) or 0.0,
        p1=_finite(ps.p1) or 0.0,
        p50=_finite(ps.p50) or 0.0,
        p99=_finite(ps.p99) or 0.0,
        lo_limit=ps.lo_limit,
        hi_limit=ps.hi_limit,
        cpk=_finite(ps.cpk) if ps.cpk is not None else None,
        out_of_limits=ps.out_of_limits,
    )


def _wafer_map_to_payload(wm: WaferMap) -> WaferMapPayload:
    return WaferMapPayload(
        extent=wm.extent,
        entry_count=len(wm.entries),
        entries=[
            WaferMapEntryPayload(
                x=e.x,
                y=e.y,
                hard_bin=e.hard_bin,
                passed=e.passed,
                part_id=e.part_id,
            )
            for e in wm.entries
        ],
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


router = APIRouter(prefix="/api/v1/stdf", tags=["stdf"])


def _persist_import(
    db: Session,
    *,
    user: User,
    filename: str,
    size_bytes: int,
    parse_duration_ms: float,
    yield_summary: YieldSummary,
    parametric_summaries: List[ParametricSummary],
    wafer_map: Optional[WaferMap],
    unknown_record_count: int,
    warnings: List[str],
) -> Optional[STDFImport]:
    """Persist one upload + its parametric summaries in a single
    transaction. Returns the saved STDFImport or None on DB failure
    (logged; never raised — a persistence miss shouldn't make the
    operator think the upload itself failed)."""

    def _finite(v: Optional[float]) -> Optional[float]:
        """JSON / DB FLOAT can't hold inf or NaN; coerce to None."""
        if v is None:
            return None
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return v

    wafer_map_json: Optional[list] = None
    x_min = x_max = y_min = y_max = None
    if wafer_map is not None:
        wafer_map_json = [
            {
                "x": e.x,
                "y": e.y,
                "hard_bin": e.hard_bin,
                "passed": e.passed,
                "part_id": e.part_id,
            }
            for e in wafer_map.entries
        ]
        x_min, x_max, y_min, y_max = wafer_map.extent

    imp = STDFImport(
        organization_id=user.organization_id,
        user_id=user.id,
        filename=filename,
        size_bytes=size_bytes,
        parse_duration_ms=parse_duration_ms,
        lot_id=yield_summary.lot_id,
        part_typ=yield_summary.part_typ,
        tstr_typ=yield_summary.tstr_typ,
        total_dut=yield_summary.total_dut,
        passed=yield_summary.passed,
        failed=yield_summary.failed,
        yield_pct=yield_summary.yield_pct,
        bin_counts={str(k): v for k, v in yield_summary.bin_counts.items()},
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        wafer_map_json=wafer_map_json,
        unknown_record_count=unknown_record_count,
        warnings=warnings,
    )

    for ps in parametric_summaries:
        imp.parametric_summaries.append(
            STDFParametricSummary(
                organization_id=user.organization_id,
                test_num=ps.test_num,
                test_txt=ps.test_txt,
                units=ps.units,
                count=ps.count,
                invalid=ps.invalid,
                mean=_finite(ps.mean) or 0.0,
                std=_finite(ps.std) or 0.0,
                min=_finite(ps.min) or 0.0,
                max=_finite(ps.max) or 0.0,
                p1=_finite(ps.p1) or 0.0,
                p50=_finite(ps.p50) or 0.0,
                p99=_finite(ps.p99) or 0.0,
                lo_limit=ps.lo_limit,
                hi_limit=ps.hi_limit,
                cpk=_finite(ps.cpk),
                out_of_limits=ps.out_of_limits,
            )
        )

    try:
        db.add(imp)
        db.commit()
        db.refresh(imp)
        return imp
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "STDF persistence failed (filename=%s): %s — returning in-memory result only",
            filename,
            exc,
        )
        db.rollback()
        return None


@router.post("/imports", response_model=STDFImportResponse)
async def upload_stdf(
    file: UploadFile = File(..., description="STDF V4 binary file"),
    user: User = Depends(require_engineer_or_above),
    db: Session = Depends(get_db),
) -> STDFImportResponse:
    """Upload an STDF file, parse it, persist it, and return yield +
    parametric Cpk + wafer-map summaries.

    Persists one row in `stdf_imports` plus N rows in
    `stdf_parametric_summaries` (tenant-scoped via the same Postgres
    RLS policy as every other tenant-scoped table). The `import_id`
    in the response is the durable handle; GET /imports/{id} re-fetches
    the same data later.

    If persistence fails for any reason, the upload still returns 200
    with `import_id=None` and the in-memory summary — the operator
    sees the result even if the DB write didn't take. Misses are
    logged at WARN; consistent misses are an alerting signal."""
    # Read the uploaded bytes with an explicit size cap. UploadFile's
    # underlying SpooledTemporaryFile already spills to disk past a
    # threshold, but the parser needs the full bytes in memory, so
    # we cap upfront.
    started = time.perf_counter()
    blob = await file.read()
    size_bytes = len(blob)

    if size_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="uploaded file is empty",
        )
    if size_bytes > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"uploaded file {size_bytes} bytes exceeds the "
                f"{_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit. "
                f"For larger files, contact platform admin to enable "
                f"chunked / job-based import."
            ),
        )

    try:
        records = list(parse_records(blob))
    except STDFParseError as exc:
        logger.warning(
            "STDF parse failed for upload %s (%d bytes): %s",
            file.filename,
            size_bytes,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"invalid STDF file: {exc}",
        ) from exc

    parse_duration_ms = (time.perf_counter() - started) * 1000.0

    # Compute summaries. These are pure functions over the record
    # list — should never raise on well-formed input. If they do,
    # let the 500 surface (it's a platform bug).
    ys = compute_yield_summary(records)
    ps_dict = compute_parametric_summary(records)
    wm = build_wafer_map(records)

    # Surface what was skipped vs ingested via the warnings list.
    unknown_records = [r for r in records if isinstance(r, UnknownRecord)]
    warnings: List[str] = []
    if unknown_records:
        # Aggregate by (rec_typ, rec_sub) for a useful summary —
        # 50× "(1, 30)" entries should be one warning, not 50.
        from collections import Counter

        skipped = Counter((r.rec_typ, r.rec_sub) for r in unknown_records)
        details = ", ".join(f"({t},{s})={n}" for (t, s), n in sorted(skipped.items()))
        warnings.append(
            f"ignored {len(unknown_records)} record(s) of unsupported " f"types: {details}"
        )
    if ys.total_dut == 0:
        warnings.append("no Part Results Records (PRR) found — yield summary is empty")
    if not ps_dict:
        warnings.append("no Parametric Test Records (PTR) found")

    parametric_payloads = sorted(
        (_parametric_to_payload(p) for p in ps_dict.values()),
        key=lambda p: p.test_num,
    )

    # Persist the import + per-test summaries. Failure to persist is
    # logged but doesn't fail the request — the operator still sees
    # the in-memory result.
    parametric_dataclasses = sorted(ps_dict.values(), key=lambda p: p.test_num)
    imp = _persist_import(
        db,
        user=user,
        filename=file.filename or "<unknown>",
        size_bytes=size_bytes,
        parse_duration_ms=parse_duration_ms,
        yield_summary=ys,
        parametric_summaries=parametric_dataclasses,
        wafer_map=wm,
        unknown_record_count=len(unknown_records),
        warnings=warnings,
    )

    return STDFImportResponse(
        import_id=str(imp.id) if imp is not None else None,
        filename=file.filename or "<unknown>",
        size_bytes=size_bytes,
        parse_duration_ms=parse_duration_ms,
        yield_summary=_yield_to_payload(ys),
        parametric_summaries=parametric_payloads,
        wafer_map=_wafer_map_to_payload(wm) if wm is not None else None,
        unknown_record_count=len(unknown_records),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# GET endpoints — list + detail
# ---------------------------------------------------------------------------


@router.get("/imports", response_model=STDFImportListResponse)
def list_imports(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    lot_id: Optional[str] = Query(default=None, description="Filter by lot id"),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> STDFImportListResponse:
    """Paginated list of past imports for the caller's organization.

    Tenant isolation is enforced by Postgres RLS — the session GUC
    is pinned to the user's org by `get_current_user`, so this query
    physically cannot return another org's imports.

    Filter by `lot_id` for "show me all imports for lot ABC" UIs.
    Sort is created_at DESC (newest first), which matches the
    `ix_stdf_imports_org_created` index for efficient pagination.
    """
    query = db.query(STDFImport)
    if lot_id is not None:
        query = query.filter(STDFImport.lot_id == lot_id)

    total = query.count()
    rows = query.order_by(STDFImport.created_at.desc()).offset(offset).limit(limit).all()
    items = [STDFImportSummaryItem(**r.to_summary_payload()) for r in rows]
    return STDFImportListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/imports/{import_id}")
def get_import(
    import_id: UUID,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Fetch one import with all parametric summaries + wafer map.

    A 404 covers both "doesn't exist" and "exists but not yours under
    RLS" — from this session's perspective the row genuinely doesn't
    exist, so distinguishing leaks tenancy info."""
    imp = db.query(STDFImport).filter(STDFImport.id == import_id).first()
    if imp is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"stdf import {import_id} not found",
        )
    return stdf_import_to_full_payload(imp)


# ---------------------------------------------------------------------------
# Trend endpoints — what fab dashboards actually display
# ---------------------------------------------------------------------------


def _iso_or_none(dt) -> Optional[str]:
    return dt.isoformat() if isinstance(dt, datetime) else None


@router.get("/trends/yield", response_model=YieldTrendResponse)
def yield_trend(
    part_typ: Optional[str] = Query(default=None, description="Filter by part type"),
    lot_id: Optional[str] = Query(default=None, description="Filter by lot id"),
    since: Optional[datetime] = Query(
        default=None,
        description="Lower bound on created_at (ISO-8601). Inclusive.",
    ),
    until: Optional[datetime] = Query(
        default=None,
        description="Upper bound on created_at (ISO-8601). Inclusive.",
    ),
    limit: int = Query(default=100, ge=1, le=1000),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> YieldTrendResponse:
    """Yield trend — one point per upload, ordered chronologically.

    The headline fab dashboard chart: "yield over time across my
    recent lots." Filter narrows to part_typ (typical for "show me
    only PMOS-A imports") or lot_id (single-lot drill-in).

    Time-window filters use `since` and `until` instead of `from`/`to`
    to avoid the Python reserved-word collision (`from` would be a
    syntax error as a kwarg). Both are inclusive bounds.

    Series is ordered created_at ASC for charting (oldest → newest
    is the natural reading order for trend lines)."""
    query = db.query(STDFImport)
    if part_typ is not None:
        query = query.filter(STDFImport.part_typ == part_typ)
    if lot_id is not None:
        query = query.filter(STDFImport.lot_id == lot_id)
    if since is not None:
        query = query.filter(STDFImport.created_at >= since)
    if until is not None:
        query = query.filter(STDFImport.created_at <= until)

    rows = query.order_by(STDFImport.created_at.asc()).limit(limit).all()
    series = [
        YieldTrendPoint(
            import_id=str(r.id),
            filename=r.filename,
            lot_id=r.lot_id,
            part_typ=r.part_typ,
            created_at=_iso_or_none(r.created_at) or "",
            total_dut=r.total_dut,
            passed=r.passed,
            failed=r.failed,
            yield_pct=r.yield_pct,
        )
        for r in rows
    ]
    return YieldTrendResponse(series=series, count=len(series))


@router.get(
    "/trends/parametric/{test_num}",
    response_model=ParametricTrendResponse,
)
def parametric_trend(
    test_num: int,
    part_typ: Optional[str] = Query(default=None),
    lot_id: Optional[str] = Query(default=None),
    since: Optional[datetime] = Query(default=None),
    until: Optional[datetime] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ParametricTrendResponse:
    """Cpk-drift trend for a single parametric test across recent uploads.

    Joins stdf_parametric_summaries → stdf_imports so we can filter
    by import-level facets (part_typ, lot_id, time window) while
    returning per-test stats. The compound index
    `ix_stdf_psum_org_test_mean` is the relevant one for the
    (organization_id, test_num) lookup.

    Returns one point per import for the given test_num — Cpk over
    time is the SPC view that catches "this test is starting to drift"
    early. test_txt + units in the top-level response are taken from
    the first non-empty values seen so the chart axis can be labeled
    without per-point repetition."""
    query = (
        db.query(STDFParametricSummary, STDFImport)
        .join(STDFImport, STDFParametricSummary.stdf_import_id == STDFImport.id)
        .filter(STDFParametricSummary.test_num == test_num)
    )
    if part_typ is not None:
        query = query.filter(STDFImport.part_typ == part_typ)
    if lot_id is not None:
        query = query.filter(STDFImport.lot_id == lot_id)
    if since is not None:
        query = query.filter(STDFImport.created_at >= since)
    if until is not None:
        query = query.filter(STDFImport.created_at <= until)

    rows = query.order_by(STDFImport.created_at.asc()).limit(limit).all()

    series: List[ParametricTrendPoint] = []
    test_txt = ""
    units = ""
    for psum, imp in rows:
        if not test_txt and psum.test_txt:
            test_txt = psum.test_txt
        if not units and psum.units:
            units = psum.units
        series.append(
            ParametricTrendPoint(
                import_id=str(imp.id),
                lot_id=imp.lot_id,
                part_typ=imp.part_typ,
                created_at=_iso_or_none(imp.created_at) or "",
                count=psum.count,
                mean=psum.mean,
                std=psum.std,
                min=psum.min,
                max=psum.max,
                lo_limit=psum.lo_limit,
                hi_limit=psum.hi_limit,
                cpk=psum.cpk,
                out_of_limits=psum.out_of_limits,
            )
        )

    return ParametricTrendResponse(
        test_num=test_num,
        test_txt=test_txt,
        units=units,
        series=series,
        count=len(series),
    )

"""HTTP API for STDF (Standard Test Data Format) ingestion.

Closes the fab-data loop end-to-end: an engineer uploads an STDF
binary, gets yield + parametric Cpk + wafer-map summaries back in
one round-trip. Mirrors the SCPI-instrument HTTP triad (sweep /
measure / source) in shape: stateless endpoint, registry-style
auth gate, typed Pydantic response.

Endpoint
--------

POST /api/v1/stdf/imports
    Content-Type: multipart/form-data
    Body: file=<STDF binary, max 100 MB>

Response (200):
    {
        filename, size_bytes, parse_duration_ms,
        yield_summary:        { total_dut, passed, failed, yield_pct, ... },
        parametric_summaries: [ { test_num, test_txt, cpk, ... }, ... ],
        wafer_map:            { extent, entries: [...] } | null,
        unknown_record_count: int,
        warnings:             [str]
    }

Why this endpoint matters
-------------------------
STDF is the binary format every modern ATE (Teradyne, Advantest,
Cohu) emits. Without an upload endpoint, the parser + summary modules
landed in #28 / #29 are library code with no operator-facing surface.
This endpoint is what turns the fab-data path from "Python library
we ship" to "drop a wafer-test file in the UI and see your yield."

Why no persistence yet
----------------------
This PR keeps scope tight — same incremental approach as the original
/iv-sweep PR that landed stateless before persistence. A follow-up
adds an `stdf_imports` table with foreign keys to lot / wafer / test
program records, so historical yield trends are queryable. The HTTP
shape stays the same; only the response gains an `import_id`.

Failure modes
-------------
  400 — invalid STDF bytes (parser raises STDFParseError)
  403 — caller not engineer-or-above
  413 — uploaded file exceeds the size cap (100 MB)
  500 — unexpected server error (parser/summary should never raise
        except as STDFParseError; treat any other exception as a bug)
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from services.shared.db.deps import get_current_user, require_engineer_or_above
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

    `unknown_record_count` is the number of records the parser couldn't
    decode (PCR, HBR, SBR, ATR, ... — the long tail the parser
    intentionally doesn't model yet). Non-zero is a hint that the file
    has data the platform isn't yet extracting; warnings explain.

    `warnings` is free-text guidance for the operator — what was
    ingested vs skipped, any obvious data-quality issues.
    """

    filename: str
    size_bytes: int
    parse_duration_ms: float
    yield_summary: YieldSummaryPayload
    parametric_summaries: List[ParametricSummaryPayload]
    wafer_map: Optional[WaferMapPayload]
    unknown_record_count: int
    warnings: List[str]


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


@router.post("/imports", response_model=STDFImportResponse)
async def upload_stdf(
    file: UploadFile = File(..., description="STDF V4 binary file"),
    _user: User = Depends(require_engineer_or_above),
) -> STDFImportResponse:
    """Upload an STDF file, parse it, and return yield + parametric
    Cpk + wafer-map summaries.

    Stateless for this PR — no DB row is created. A follow-up adds
    persistence with foreign keys to the existing wafer/lot/test-program
    schema."""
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

    return STDFImportResponse(
        filename=file.filename or "<unknown>",
        size_bytes=size_bytes,
        parse_duration_ms=parse_duration_ms,
        yield_summary=_yield_to_payload(ys),
        parametric_summaries=parametric_payloads,
        wafer_map=_wafer_map_to_payload(wm) if wm is not None else None,
        unknown_record_count=len(unknown_records),
        warnings=warnings,
    )

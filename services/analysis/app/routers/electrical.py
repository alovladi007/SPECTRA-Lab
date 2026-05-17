"""HTTP API exposing the electrical characterization method libraries.

The platform ships rich numerical method libraries under
`services/analysis/app/methods/electrical/` (BJT, MOSFET, 4PP, Hall,
C-V, DLTS, solar cell) — these are well-tested Python functions that
take measurement arrays and return extracted parameters (β, Vth,
mobility, sheet resistance, doping profile, etc.).

Until this module, none of those libraries had HTTP endpoints — the
frontend pages under `/dashboard/electrical/*` called paths like
`/api/v1/electrical/bjt/analyze-gummel` that didn't exist on any
backend, so every BJT/MOSFET dashboard 404'd.

This router wires the BJT functions to URLs. MOSFET / 4PP / Hall /
C-V / solar cell follow the same pattern and will land in follow-up
PRs — kept out of this one to keep the diff reviewable.

Endpoints
---------

POST /api/v1/electrical/bjt/analyze-gummel
    Body: { vbe, ic, ib, config? }
    Returns: bjt parameter dict (β, Is, ideality factors, quality score, ...)

POST /api/v1/electrical/bjt/analyze-output
    Body: { vce, ic, ib_values, config? }
    Returns: output-curve analysis (Early voltage, saturation regions, ...)

Why no auth gate
----------------
These endpoints are pure functions — they take input arrays in the
request body and return derived quantities. No I/O, no instrument
energization, no persistence. Auth would be appropriate when these
start writing results to a `characterization_runs` table; until then,
the same dashboard-only-access posture as the other analytical
endpoints (read-only inference) applies.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from ..methods.electrical.bjt import (
    BJTAnalysisError,
    analyze_bjt_gummel,
    analyze_bjt_output,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/electrical", tags=["electrical"])


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class BJTGummelRequest(BaseModel):
    """Body of POST /bjt/analyze-gummel.

    `vbe` / `ic` / `ib` must be parallel arrays (same length, ≥10 points).
    `config` is the optional analysis-tuning dict — see
    `methods.electrical.bjt_analysis.analyze_bjt_gummel` docstring for the
    full key set; common overrides are `vce` (collector-emitter voltage
    during the sweep) and `transistor_type` ('npn' | 'pnp')."""

    vbe: List[float] = Field(..., description="Base-emitter voltage sweep (V)")
    ic: List[float] = Field(..., description="Collector currents (A)")
    ib: List[float] = Field(..., description="Base currents (A)")
    config: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional config overrides (vce, temperature, transistor_type, ...)",
    )


class BJTOutputRequest(BaseModel):
    """Body of POST /bjt/analyze-output.

    `ic` is a 2-D array (one inner list per IB step, each of length
    len(vce)). FastAPI / Pydantic doesn't validate the inner shapes —
    that's the analyzer's job; mismatches produce a 400 with the
    BJTAnalysisError message in the response body."""

    vce: List[float] = Field(..., description="Collector-emitter voltage sweep (V)")
    ic: List[List[float]] = Field(
        ...,
        description=(
            "Collector currents (A). Shape: (n_ib, n_vce). The outer dimension "
            "must match `ib_values`; the inner must match `vce`."
        ),
    )
    ib_values: List[float] = Field(..., description="Base current values, one per row of `ic`")
    config: Optional[Dict[str, Any]] = Field(default=None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy arrays / scalars to JSON-native Python.

    The analyzer functions return dicts containing numpy types that
    FastAPI's default JSONEncoder doesn't know how to serialize. Rather
    than register a custom encoder globally, we render the result tree
    once at the boundary.
    """
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        # np.float64, np.int64, np.bool_, etc. — unwrap to native Python.
        return obj.item()
    if isinstance(obj, float):
        # JSON can't represent NaN / inf. Coerce to None so consumers
        # don't have to handle non-finite floats.
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    return obj


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/bjt/analyze-gummel")
def bjt_analyze_gummel(request: BJTGummelRequest) -> Dict[str, Any]:
    """Analyze a BJT Gummel plot — Ic, Ib vs Vbe at constant Vce.

    Extracts current gain (β), saturation currents, ideality factors,
    and a 0-100 quality score. See the method library docstring for
    the full result schema.

    Failure modes:
      400 — input arrays mismatched, too short (<10 points), or non-finite
      500 — unexpected analyzer crash (numerical instability, etc.)
    """
    try:
        result = analyze_bjt_gummel(
            vbe=np.asarray(request.vbe, dtype=float),
            ic=np.asarray(request.ic, dtype=float),
            ib=np.asarray(request.ib, dtype=float),
            config=request.config,
        )
    except BJTAnalysisError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"BJT Gummel analysis failed: {exc}",
        ) from exc
    return _to_json_safe(result)


@router.post("/bjt/analyze-output")
def bjt_analyze_output(request: BJTOutputRequest) -> Dict[str, Any]:
    """Analyze BJT output characteristics — Ic vs Vce at multiple Ib.

    Returns per-curve analysis (saturation region, active region,
    breakdown indicators) plus Early voltage extraction across the
    family of curves.

    The `ic` field must be a 2-D array with shape (len(ib_values),
    len(vce)). Shape mismatches surface as 400.
    """
    try:
        result = analyze_bjt_output(
            vce=np.asarray(request.vce, dtype=float),
            ic=np.asarray(request.ic, dtype=float),
            ib_values=list(request.ib_values),
            config=request.config,
        )
    except BJTAnalysisError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"BJT output analysis failed: {exc}",
        ) from exc
    except (ValueError, TypeError) as exc:
        # Shape / type errors from numpy.asarray on the nested list, or
        # downstream indexing errors when ib_values count doesn't match.
        logger.warning("BJT output analysis input-shape error: %s", exc, exc_info=False)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"BJT output analysis input-shape error: {exc}",
        ) from exc
    return _to_json_safe(result)

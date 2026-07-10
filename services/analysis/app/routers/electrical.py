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
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from services.shared.db.deps import get_current_user

from ..methods.electrical.bjt import (
    BJTAnalysisError,
    analyze_bjt_gummel,
    analyze_bjt_output,
)
from ..methods.electrical.cv_profiling_lite import (
    CVAnalysisError,
    analyze_mos_cv,
    analyze_schottky_cv,
)
from ..methods.electrical.mosfet import (
    MOSFETAnalysisError,
    analyze_mosfet_output,
    analyze_mosfet_transfer,
)
from ..methods.electrical.transport import four_point_probe, hall_effect
from ..methods.electrical.solar_cell import analyze_solar_cell
from ..methods.electrical.pcd import analyze_pcd
from ..methods.electrical.dlts import analyze_dlts, GAMMA_SI_ELECTRONS
from ..methods.electrical.ebic import analyze_ebic

logger = logging.getLogger(__name__)

# All electrical-analysis endpoints require an authenticated user (same
# pattern as the CMP/PVD routers). Compute-only surface: any authenticated
# user may run them — no role guard. The dependency lives on the router
# itself so every current and future route is gated by default.
router = APIRouter(
    prefix="/api/v1/electrical",
    tags=["electrical"],
    dependencies=[Depends(get_current_user)],
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class BJTGummelRequest(BaseModel):
    """Body of POST /bjt/analyze-gummel.

    `vbe` / `ic` / `ib` must be parallel arrays (same length, ≥10 points).
    `config` is the optional analysis-tuning dict — see
    `methods.electrical.bjt.analyze_bjt_gummel` docstring for the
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


# ---------------------------------------------------------------------------
# MOSFET schemas + endpoints
# ---------------------------------------------------------------------------


class MOSFETTransferRequest(BaseModel):
    """Body of POST /mosfet/analyze-transfer.

    `voltage_gate` and `current_drain` must be parallel arrays (≥10
    points). `vds_fixed` is the constant V_DS at which the sweep ran.
    Geometry fields are in SI: width/length in metres, oxide_thickness
    in metres. The frontend converts µm/nm before sending."""

    device_type: str = Field(default="n-mos", description="'n-mos' or 'p-mos'")
    voltage_gate: List[float] = Field(..., description="V_GS sweep (V)")
    current_drain: List[float] = Field(..., description="I_D measurements (A)")
    vds_fixed: float = Field(..., description="Constant V_DS during the sweep (V)")
    width: float = Field(default=10e-6, description="Channel width (m)")
    length: float = Field(default=1e-6, description="Channel length (m)")
    oxide_thickness: float = Field(default=5e-9, description="Gate oxide thickness (m)")
    config: Optional[Dict[str, Any]] = Field(default=None)


class MOSFETOutputRequest(BaseModel):
    """Body of POST /mosfet/analyze-output. `current_drain` is 2-D
    with shape (n_vgs, n_vds)."""

    device_type: str = Field(default="n-mos")
    voltage_drain_array: List[float] = Field(..., description="V_DS sweep (V)")
    current_drain: List[List[float]] = Field(
        ...,
        description="I_D matrix, shape (n_vgs, n_vds), units A",
    )
    voltage_gate_array: List[float] = Field(
        ..., description="V_GS values, one per row of current_drain"
    )
    width: float = Field(default=10e-6)
    length: float = Field(default=1e-6)
    oxide_thickness: float = Field(default=5e-9)
    config: Optional[Dict[str, Any]] = Field(default=None)


@router.post("/mosfet/analyze-transfer")
def mosfet_analyze_transfer(request: MOSFETTransferRequest) -> Dict[str, Any]:
    """Extract Vth, gm peak, subthreshold slope, on/off ratio, μ_peak.

    400 on length mismatch / <10 points / non-finite / weak active region.
    """
    try:
        result = analyze_mosfet_transfer(
            voltage_gate=np.asarray(request.voltage_gate, dtype=float),
            current_drain=np.asarray(request.current_drain, dtype=float),
            vds_fixed=request.vds_fixed,
            device_type=request.device_type,
            width=request.width,
            length=request.length,
            oxide_thickness=request.oxide_thickness,
            config=request.config,
        )
    except MOSFETAnalysisError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"MOSFET transfer analysis failed: {exc}",
        ) from exc
    return _to_json_safe(result)


@router.post("/mosfet/analyze-output")
def mosfet_analyze_output(request: MOSFETOutputRequest) -> Dict[str, Any]:
    """Extract per-V_GS saturation knee, g_ds, λ, mean λ across curves."""
    try:
        result = analyze_mosfet_output(
            voltage_drain_array=np.asarray(request.voltage_drain_array, dtype=float),
            current_drain=np.asarray(request.current_drain, dtype=float),
            voltage_gate_array=list(request.voltage_gate_array),
            device_type=request.device_type,
            width=request.width,
            length=request.length,
            oxide_thickness=request.oxide_thickness,
            config=request.config,
        )
    except MOSFETAnalysisError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"MOSFET output analysis failed: {exc}",
        ) from exc
    except (ValueError, TypeError) as exc:
        logger.warning("MOSFET output input-shape error: %s", exc, exc_info=False)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"MOSFET output input-shape error: {exc}",
        ) from exc
    return _to_json_safe(result)


# ---------------------------------------------------------------------------
# C-V profiling schemas + endpoints
# ---------------------------------------------------------------------------


class CVMOSRequest(BaseModel):
    """Body of POST /cv-profiling/analyze-mos.

    `voltage` and `capacitance` are parallel arrays (≥10 points).
    `area` in cm² is the device gate area. `substrate_type` is
    'p-type' or 'n-type'."""

    voltage: List[float] = Field(..., description="Gate voltage sweep (V)")
    capacitance: List[float] = Field(..., description="C measurements (F)")
    frequency: float = Field(default=1e6, description="Probe frequency (Hz)")
    area: float = Field(default=1e-4, description="Gate area (cm²)")
    substrate_type: str = Field(default="p-type")
    config: Optional[Dict[str, Any]] = Field(default=None)


class CVSchottkyRequest(BaseModel):
    """Body of POST /cv-profiling/analyze-schottky. Same shape as MOS,
    plus the canonical n-type default for Schottky barriers on n-Si."""

    voltage: List[float] = Field(..., description="Applied voltage (V)")
    capacitance: List[float] = Field(..., description="C measurements (F)")
    frequency: float = Field(default=1e6)
    area: float = Field(default=1e-4)
    substrate_type: str = Field(default="n-type")
    config: Optional[Dict[str, Any]] = Field(default=None)


@router.post("/cv-profiling/analyze-mos")
def cv_analyze_mos(request: CVMOSRequest) -> Dict[str, Any]:
    """Extract Cox, t_ox, V_fb, V_th, substrate doping from a MOS C-V trace."""
    try:
        result = analyze_mos_cv(
            voltage=np.asarray(request.voltage, dtype=float),
            capacitance=np.asarray(request.capacitance, dtype=float),
            frequency=request.frequency,
            area=request.area,
            substrate_type=request.substrate_type,
            config=request.config,
        )
    except CVAnalysisError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"MOS C-V analysis failed: {exc}",
        ) from exc
    return _to_json_safe(result)


@router.post("/cv-profiling/analyze-schottky")
def cv_analyze_schottky(request: CVSchottkyRequest) -> Dict[str, Any]:
    """Extract V_bi, doping concentration, barrier height from a
    Schottky-diode C-V trace via 1/C² vs V linear fit."""
    try:
        result = analyze_schottky_cv(
            voltage=np.asarray(request.voltage, dtype=float),
            capacitance=np.asarray(request.capacitance, dtype=float),
            frequency=request.frequency,
            area=request.area,
            substrate_type=request.substrate_type,
            config=request.config,
        )
    except CVAnalysisError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Schottky C-V analysis failed: {exc}",
        ) from exc
    return _to_json_safe(result)


# ---------------------------------------------------------------------------
# Resistance & Mobility — four-point probe + Hall effect (transport.py)
# ---------------------------------------------------------------------------


class FourPointProbeRequest(BaseModel):
    voltage_v: float = Field(..., description="Measured voltage across the inner probes (V)")
    current_a: float = Field(..., description="Forced current through the outer probes (A)")
    thickness_cm: Optional[float] = Field(
        None, description="Film thickness (cm); enables resistivity"
    )


class HallRequest(BaseModel):
    hall_voltage_v: float = Field(..., description="Hall voltage V_H (V); sign sets carrier type")
    current_a: float = Field(..., description="Bias current I (A)")
    magnetic_field_t: float = Field(..., description="Applied magnetic field B (T)")
    thickness_cm: float = Field(..., description="Sample thickness (cm)")
    resistivity_ohm_cm: Optional[float] = Field(
        None, description="Resistivity ρ (Ω·cm), for mobility"
    )
    sheet_resistance_ohm_sq: Optional[float] = Field(
        None, description="Sheet resistance R_s (Ω/sq), for mobility (ρ = R_s·t)"
    )


@router.post("/four-point-probe/analyze")
def four_point_probe_analyze(request: FourPointProbeRequest) -> Dict[str, Any]:
    """Sheet resistance + resistivity from a collinear four-point-probe measurement."""
    try:
        return four_point_probe(
            request.voltage_v, request.current_a, thickness_cm=request.thickness_cm
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Four-point-probe analysis failed: {exc}",
        ) from exc


@router.post("/hall/analyze")
def hall_analyze(request: HallRequest) -> Dict[str, Any]:
    """Hall coefficient, carrier type/concentration and Hall mobility."""
    try:
        return hall_effect(
            request.hall_voltage_v,
            request.current_a,
            request.magnetic_field_t,
            thickness_cm=request.thickness_cm,
            resistivity_ohm_cm=request.resistivity_ohm_cm,
            sheet_resistance_ohm_sq=request.sheet_resistance_ohm_sq,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Hall analysis failed: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# Solar cell — illuminated I-V (Voc / Isc / fill factor / efficiency)
# ---------------------------------------------------------------------------


class SolarCellRequest(BaseModel):
    voltage: List[float] = Field(..., description="Voltage sweep (V), ascending")
    current: List[float] = Field(
        ..., description="Illuminated current (A); +I_sc at V=0, falling to 0 at V_oc"
    )
    cell_area_cm2: Optional[float] = Field(None, description="Cell area (cm²); enables efficiency")
    irradiance_w_cm2: float = Field(
        0.1, description="Incident irradiance (W/cm²); default AM1.5G one-sun = 0.1"
    )


@router.post("/solar-cell/analyze")
def solar_cell_analyze(request: SolarCellRequest) -> Dict[str, Any]:
    """Extract Voc, Isc, fill factor and power-conversion efficiency from an
    illuminated solar-cell I-V sweep."""
    try:
        return analyze_solar_cell(
            request.voltage,
            request.current,
            cell_area_cm2=request.cell_area_cm2,
            irradiance_w_cm2=request.irradiance_w_cm2,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Solar-cell analysis failed: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# Photoconductance decay (PCD) — effective minority-carrier lifetime
# ---------------------------------------------------------------------------


class PCDRequest(BaseModel):
    time_s: List[float] = Field(..., description="Time stamps (seconds)")
    signal: List[float] = Field(..., description="Photoconductance / excess-carrier signal (a.u.)")
    fit_floor_fraction: float = Field(
        0.05, description="Fit the decay only while above this fraction of the peak"
    )


@router.post("/pcd/analyze")
def pcd_analyze(request: PCDRequest) -> Dict[str, Any]:
    """Effective minority-carrier lifetime from a photoconductance-decay transient."""
    try:
        return analyze_pcd(
            request.time_s, request.signal, fit_floor_fraction=request.fit_floor_fraction
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"PCD analysis failed: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# DLTS — trap activation energy + capture cross-section (Arrhenius)
# ---------------------------------------------------------------------------


class DLTSRequest(BaseModel):
    temperatures_k: List[float] = Field(
        ..., description="Temperatures (K), one per rate-window peak"
    )
    emission_rates_per_s: List[float] = Field(..., description="Thermal emission rates e_n (s⁻¹)")
    gamma_cm2_s_k2: float = Field(
        GAMMA_SI_ELECTRONS, description="Arrhenius prefactor γ (material/carrier dependent)"
    )


@router.post("/dlts/analyze")
def dlts_analyze(request: DLTSRequest) -> Dict[str, Any]:
    """Trap activation energy + capture cross-section from a DLTS Arrhenius plot."""
    try:
        return analyze_dlts(
            request.temperatures_k,
            request.emission_rates_per_s,
            gamma_cm2_s_k2=request.gamma_cm2_s_k2,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"DLTS analysis failed: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# EBIC — minority-carrier diffusion length from a line scan
# ---------------------------------------------------------------------------


class EBICRequest(BaseModel):
    distance_um: List[float] = Field(..., description="Position along the line scan (µm)")
    current: List[float] = Field(..., description="EBIC current (a.u.); peaks at the junction")
    fit_floor_fraction: float = Field(
        0.05, description="Fit the decay only while above this fraction of the peak"
    )


@router.post("/ebic/analyze")
def ebic_analyze(request: EBICRequest) -> Dict[str, Any]:
    """Minority-carrier diffusion length from an EBIC line-scan decay."""
    try:
        return analyze_ebic(
            request.distance_um, request.current, fit_floor_fraction=request.fit_floor_fraction
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"EBIC analysis failed: {exc}",
        ) from exc

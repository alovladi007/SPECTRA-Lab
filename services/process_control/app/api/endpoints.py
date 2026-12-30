"""SPC and Virtual Metrology endpoints for the Process Control service.

History (Session 2.2, 2026-05-02):

    The previous version of this file contained 22 stub endpoints for
    ion implantation and RTP profiles/telemetry/start/stop, all marked
    `# TODO: Implement ...` and returning placeholder JSON. Those have
    been removed. The full surface they were stubbing now lives in the
    modern routers under app/routers/:

        app/routers/ion.py        — ion implant runs, lifecycle, sims
        app/routers/rtp.py        — RTP runs, recipe validation
        app/routers/jobs.py       — Celery job status / cancellation
        app/routers/websocket.py  — real-time telemetry streaming

    Those routers have RBAC via app.auth, persistent JobStore, Celery
    integration, and end-to-end streaming. They are registered by
    app/main.py.

    What stays in this file: SPC and VM endpoints. They were also stubs
    before; they now write to the shared DB models (services/shared/db/models.py
    SPCSeries / SPCPoint / SPCAlert / VMFeatureSet / VMModel) and use
    the SPC engine in services/shared/spc/engine.py for control limits
    and Western Electric rule checking.

    The service-level Dockerfile (services/process_control/Dockerfile)
    sets PYTHONPATH=/app:/app/services/shared so both `from app.X` and
    `from services.shared.X` imports resolve.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from math import isfinite
from typing import Annotated, Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import AfterValidator, BaseModel, Field, FiniteFloat, field_validator, model_validator
from sqlalchemy.orm import Session

from services.shared.db.deps import (
    get_current_user,
    get_db,
    require_engineer_or_above,
)
from services.shared.db.models import (
    SPCAlert,
    SPCPoint,
    SPCSeries,
    User,
    VMFeatureSet,
    VMModel,
)
from services.shared.spc.engine import SPCEngine

logger = logging.getLogger(__name__)


# ============================================================================
# Routers
# ============================================================================

spc_router = APIRouter(prefix="/api/v1/spc", tags=["SPC"])
vm_router = APIRouter(prefix="/api/v1/vm", tags=["Virtual Metrology"])


# ============================================================================
# Pydantic Schemas — SPC
# ============================================================================


def _individual_chart(chart_type: Optional[str], subgroup_size: Optional[int]) -> bool:
    # Subgroup means and smoothed statistics need their own control limits.
    # Applying those limits to each raw observation creates false alerts.
    return chart_type == "I-MR" and subgroup_size == 1


class SPCSeriesCreate(BaseModel):
    """Request body for creating an SPC series."""

    name: str = Field(..., max_length=255)
    path: str = Field(..., max_length=500, description="Hierarchical path 'project/method/metric'")
    entity_type: str = Field(
        ...,
        max_length=100,
        description="What kind of entity is being monitored (instrument, run, recipe, ...)",
    )
    metric: str = Field(..., max_length=255)
    chart_type: str = Field("I-MR", max_length=20, description="One of I-MR, Xbar-R, EWMA, CUSUM")
    subgroup_size: int = Field(1, ge=1)
    entity_id: Optional[UUID] = None
    ctrl_lcl: Optional[FiniteFloat] = None
    ctrl_ucl: Optional[FiniteFloat] = None
    spec_lcl: Optional[FiniteFloat] = None
    spec_ucl: Optional[FiniteFloat] = None

    @model_validator(mode="after")
    def validate_limits(self):
        # Western Electric checks derive a center and sigma from both control
        # limits. A specification alone may legitimately be one-sided.
        if (self.ctrl_lcl is None) != (self.ctrl_ucl is None):
            raise ValueError("Supply both control limits or omit both")
        if self.ctrl_lcl is not None and not _individual_chart(self.chart_type, self.subgroup_size):
            raise ValueError("Automatic checks require an I-MR chart with subgroup size 1")
        for low, high in ((self.ctrl_lcl, self.ctrl_ucl), (self.spec_lcl, self.spec_ucl)):
            if low is not None and high is not None and low >= high:
                raise ValueError("The lower limit must be below the matching upper limit")
        return self


def _spc_utc(value: datetime) -> datetime:
    """Return the same instant in UTC for a new result and its stored history.

    PostgreSQL can return a session offset. SQLite drops offsets on read,
    and our writes use UTC for each of these fields.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


SPCTimestamp = Annotated[datetime, AfterValidator(_spc_utc)]


class SPCSeriesResponse(BaseModel):
    id: UUID
    organization_id: UUID
    name: str
    path: str
    entity_type: str
    entity_id: Optional[UUID] = None
    metric: str
    chart_type: Optional[str] = None
    subgroup_size: Optional[int] = None
    ctrl_lcl: Optional[float] = None
    ctrl_ucl: Optional[float] = None
    spec_lcl: Optional[float] = None
    spec_ucl: Optional[float] = None
    created_at: SPCTimestamp

    class Config:
        from_attributes = True


class SPCPointCreate(BaseModel):
    value: FiniteFloat
    subgroup: Optional[str] = Field(None, max_length=255)


class SPCPointResponse(BaseModel):
    id: UUID
    series_id: UUID
    ts: SPCTimestamp
    value: Optional[float]
    subgroup: Optional[str] = None
    moving_range: Optional[float] = None
    violations: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("value", "moving_range")
    @classmethod
    def normalize_legacy_number(cls, value):
        # Keep the historical record and its position in pagination. Null
        # explicitly identifies an unavailable reading instead of a zero.
        return value if value is not None and isfinite(value) else None

    @field_validator("violations", mode="before")
    @classmethod
    def normalize_rule_checks(cls, value):
        # Older rows may lack a result or store rule names as a plain array.
        # A missing result stays distinct from a completed check with no flags.
        if isinstance(value, list):
            value = {"rules": value}
        if not isinstance(value, dict):
            return {}
        names = value.get("rules")
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            return value
        return {key: item for key, item in value.items() if key != "rules"}

    class Config:
        from_attributes = True


class SPCPointResult(BaseModel):
    """Wraps an SPCPoint plus any new alerts raised by adding it."""

    point: SPCPointResponse
    new_alerts: List["SPCAlertResponse"] = []


class SPCAlertResponse(BaseModel):
    id: UUID
    series_id: UUID
    point_id: UUID
    rule: str
    severity: str
    summary: str
    acknowledged: bool
    opened_at: SPCTimestamp
    acknowledged_at: Optional[SPCTimestamp] = None

    class Config:
        from_attributes = True


SPCPointResult.update_forward_refs()


# ============================================================================
# Pydantic Schemas — VM
# ============================================================================


class VMFeatureSetCreate(BaseModel):
    name: str = Field(..., max_length=200)
    features: Dict[str, Any]
    target_metrics: Dict[str, Any]
    instrument_id: Optional[UUID] = None
    preprocessing: Dict[str, Any] = {}


class VMFeatureSetResponse(BaseModel):
    id: UUID
    organization_id: UUID
    name: str
    instrument_id: Optional[UUID] = None
    features: Dict[str, Any]
    target_metrics: Dict[str, Any]
    preprocessing: Dict[str, Any] = {}
    active: bool
    created_at: datetime

    class Config:
        from_attributes = True


class VMPredictRequest(BaseModel):
    """Telemetry blob to feed into a deployed VM model."""

    telemetry: Dict[str, Any]


class VMPredictResponse(BaseModel):
    model_id: UUID
    predictions: Dict[str, Any]
    timestamp: datetime
    note: Optional[str] = None


class VMModelDeployRequest(BaseModel):
    deploy: bool = True


class VMModelResponse(BaseModel):
    id: UUID
    organization_id: UUID
    feature_set_id: UUID
    name: str
    version: str
    model_type: str
    deployed: bool
    approved_by: Optional[UUID] = None
    approved_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


# ============================================================================
# SPC Endpoints
# ============================================================================


@spc_router.post(
    "/series",
    response_model=SPCSeriesResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_spc_series(
    body: SPCSeriesCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a new SPC control chart series.

    **Permissions**: engineer, pi, admin
    """
    series = SPCSeries(
        organization_id=current_user.organization_id,
        name=body.name,
        path=body.path,
        entity_type=body.entity_type,
        entity_id=body.entity_id,
        metric=body.metric,
        chart_type=body.chart_type,
        subgroup_size=body.subgroup_size,
        ctrl_lcl=body.ctrl_lcl,
        ctrl_ucl=body.ctrl_ucl,
        spec_lcl=body.spec_lcl,
        spec_ucl=body.spec_ucl,
    )
    db.add(series)
    db.commit()
    db.refresh(series)
    logger.info(
        "spc.series.created series_id=%s metric=%s by user_id=%s",
        series.id,
        series.metric,
        current_user.id,
    )
    return series


@spc_router.get("/series", response_model=List[SPCSeriesResponse])
def list_spc_series(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    metric: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List SPC series in the caller's organization."""
    query = db.query(SPCSeries).filter(
        SPCSeries.organization_id == current_user.organization_id,
    )
    if metric:
        query = query.filter(SPCSeries.metric == metric)
    return (
        query.order_by(SPCSeries.created_at.desc(), SPCSeries.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


@spc_router.get("/series/{series_id}", response_model=SPCSeriesResponse)
def get_spc_series(
    series_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    series = (
        db.query(SPCSeries)
        .filter(
            SPCSeries.id == series_id,
            SPCSeries.organization_id == current_user.organization_id,
        )
        .first()
    )
    if not series:
        raise HTTPException(status_code=404, detail="SPC series not found")
    return series


@spc_router.get("/series/{series_id}/points", response_model=List[SPCPointResponse])
def list_spc_points(
    series_id: UUID,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Read a page of the caller's measurement history, newest first."""
    get_spc_series(series_id, db, current_user)
    return (
        db.query(SPCPoint)
        .filter(
            SPCPoint.series_id == series_id,
            SPCPoint.organization_id == current_user.organization_id,
        )
        .order_by(SPCPoint.ts.desc(), SPCPoint.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


@spc_router.post(
    "/series/{series_id}/points",
    response_model=SPCPointResult,
    status_code=status.HTTP_201_CREATED,
)
def add_spc_point(
    series_id: UUID,
    body: SPCPointCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Append a measurement to an SPC series.

    Computes moving range, evaluates Western Electric rules against the
    series's existing points, and persists alerts for any new violations.

    **Permissions**: engineer, pi, admin
    """
    series = (
        db.query(SPCSeries)
        .filter(
            SPCSeries.id == series_id,
            SPCSeries.organization_id == current_user.organization_id,
        )
        # Keep the previous reading stable until this point and all its
        # rule decisions commit. Independent series do not block each other.
        .with_for_update()
        .populate_existing()
        .first()
    )
    if not series:
        raise HTTPException(status_code=404, detail="SPC series not found")

    # Pull the recent history once so we can compute MR + run rules in
    # one pass. 30 points covers every Western Electric window.
    recent_points = (
        db.query(SPCPoint)
        .filter(
            SPCPoint.series_id == series_id,
            SPCPoint.organization_id == current_user.organization_id,
        )
        .order_by(SPCPoint.ts.desc(), SPCPoint.id.desc())
        .limit(30)
        .all()
    )
    history_values = []
    for previous in recent_points:
        # A missing or nonfinite observation interrupts a consecutive run.
        if previous.value is None or not isfinite(previous.value):
            break
        history_values.append(previous.value)
    history_values.reverse()
    individual = _individual_chart(series.chart_type, series.subgroup_size)
    moving_range = abs(body.value - history_values[-1]) if individual and history_values else None

    point = SPCPoint(
        organization_id=current_user.organization_id,
        series_id=series_id,
        ts=datetime.now(timezone.utc),
        value=body.value,
        subgroup=body.subgroup,
        moving_range=moving_range,
        violations={},
    )
    db.add(point)
    db.flush()  # need point.id before we can attach alerts

    # Evaluate Western Electric rules on the series-so-far. The engine
    # returns violations for every point in the window; we only persist
    # alerts for the point we just added (i.e. index == len-1). The
    # SPCEngine API is static — methods are called as classmethods, no
    # instance is constructed.
    new_alerts: List[SPCAlert] = []
    # Rule 1 applies to the first measurement too. The engine checks the
    # required window length independently for each of the other rules.
    if (
        individual
        and series.ctrl_lcl is not None
        and series.ctrl_ucl is not None
        and isfinite(series.ctrl_lcl)
        and isfinite(series.ctrl_ucl)
        and series.ctrl_ucl > series.ctrl_lcl
    ):
        center_line = series.ctrl_lcl / 2 + series.ctrl_ucl / 2
        try:
            from services.shared.spc.engine import SPCLimits

            # Derive 2σ warning limits from the 3σ control limits the
            # series already has. Required by WE Rule 2 (the engine
            # crashes if warning_high/low are None).
            three_sigma = series.ctrl_ucl - center_line
            two_sigma = three_sigma * (2.0 / 3.0)

            limits = SPCLimits(
                center_line=center_line,
                ucl=series.ctrl_ucl,
                lcl=series.ctrl_lcl,
                usl=series.spec_ucl,
                lsl=series.spec_lcl,
                warning_high=center_line + two_sigma,
                warning_low=center_line - two_sigma,
            )
            full_window = history_values + [body.value]
            violations = SPCEngine.check_western_electric_rules(full_window, limits)
            current_index = len(history_values)  # index of the just-appended point
            for v in violations:
                if v.index == current_index:
                    alert = SPCAlert(
                        organization_id=current_user.organization_id,
                        series_id=series_id,
                        point_id=point.id,
                        opened_at=point.ts,
                        rule=v.rule,
                        severity=v.severity,
                        alert_type="western_electric",
                        rule_violated=v.rule,
                        description=v.description,
                        summary=f"{v.rule}: {v.description}",
                        details={"value": body.value, "rule": v.rule},
                    )
                    new_alerts.append(alert)
            point.violations = {"rules": [v.rule for v in violations if v.index == current_index]}
        except Exception as exc:
            new_alerts.clear()
            # SPC engine is best-effort here; a malformed series shouldn't
            # block point ingestion. Log and continue with an empty
            # violations record.
            logger.warning(
                "spc.point.rule_eval_failed series_id=%s err=%s; persisting point without rule check",
                series_id,
                exc,
            )

    db.add_all(new_alerts)
    db.flush()
    payload = SPCPointResult(
        point=SPCPointResponse.model_validate(point),
        new_alerts=[SPCAlertResponse.model_validate(alert) for alert in new_alerts],
    )
    db.commit()
    # A rolled-back alert must not reach the operations dashboard.
    if payload.new_alerts:
        try:
            from services.shared.observability import SPC_ALERTS_TOTAL

            for alert in payload.new_alerts:
                SPC_ALERTS_TOTAL.labels(
                    service="process_control",
                    rule=alert.rule,
                    severity=alert.severity,
                ).inc()
        except Exception:  # pragma: no cover
            logger.warning("SPC alert counter unavailable after commit")

    logger.info(
        "spc.point.added series_id=%s value=%s violations=%s by user_id=%s",
        series_id,
        body.value,
        len(new_alerts),
        current_user.id,
    )

    return payload


@spc_router.get("/alerts", response_model=List[SPCAlertResponse])
def list_spc_alerts(
    acknowledged: Optional[bool] = None,
    series_id: Optional[UUID] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List SPC alerts for the caller's organization."""
    query = db.query(SPCAlert).filter(
        SPCAlert.organization_id == current_user.organization_id,
    )
    if acknowledged is not None:
        query = query.filter(SPCAlert.acknowledged == acknowledged)
    if series_id is not None:
        query = query.filter(SPCAlert.series_id == series_id)
    return (
        query.order_by(SPCAlert.opened_at.desc(), SPCAlert.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


@spc_router.post("/alerts/{alert_id}/acknowledge", response_model=SPCAlertResponse)
def acknowledge_alert(
    alert_id: UUID,
    notes: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Acknowledge an SPC alert.

    **Permissions**: engineer, pi, admin
    """
    alert = (
        db.query(SPCAlert)
        .filter(
            SPCAlert.id == alert_id,
            SPCAlert.organization_id == current_user.organization_id,
        )
        # Only the first acknowledgement may set the actor and timestamp.
        .with_for_update()
        .populate_existing()
        .first()
    )
    if not alert:
        raise HTTPException(status_code=404, detail="SPC alert not found")

    if alert.acknowledged:
        return alert  # idempotent

    alert.acknowledged = True
    alert.acknowledged_by = current_user.id
    alert.acknowledged_at = datetime.now(timezone.utc)
    if notes:
        alert.resolution_notes = notes

    db.commit()
    db.refresh(alert)
    logger.info(
        "spc.alert.acknowledged alert_id=%s rule=%s by user_id=%s",
        alert.id,
        alert.rule,
        current_user.id,
    )
    return alert


# ============================================================================
# VM Endpoints
# ============================================================================


@vm_router.post(
    "/feature-sets",
    response_model=VMFeatureSetResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_vm_feature_set(
    body: VMFeatureSetCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a new VM feature engineering configuration."""
    feature_set = VMFeatureSet(
        organization_id=current_user.organization_id,
        name=body.name,
        instrument_id=body.instrument_id,
        features=body.features,
        target_metrics=body.target_metrics,
        preprocessing=body.preprocessing,
    )
    db.add(feature_set)
    db.commit()
    db.refresh(feature_set)
    logger.info(
        "vm.feature_set.created id=%s name=%s by user_id=%s",
        feature_set.id,
        feature_set.name,
        current_user.id,
    )
    return feature_set


@vm_router.get("/feature-sets", response_model=List[VMFeatureSetResponse])
def list_vm_feature_sets(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    active: Optional[bool] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List VM feature sets in the caller's organization."""
    query = db.query(VMFeatureSet).filter(
        VMFeatureSet.organization_id == current_user.organization_id,
    )
    if active is not None:
        query = query.filter(VMFeatureSet.active == active)
    return query.order_by(VMFeatureSet.created_at.desc()).offset(skip).limit(limit).all()


@vm_router.get("/models/{model_id}", response_model=VMModelResponse)
def get_vm_model(
    model_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    model = (
        db.query(VMModel)
        .filter(
            VMModel.id == model_id,
            VMModel.organization_id == current_user.organization_id,
        )
        .first()
    )
    if not model:
        raise HTTPException(status_code=404, detail="VM model not found")
    return model


def _build_vm_features(feature_cls, telemetry: Dict[str, Any]):
    """Construct a VM feature dataclass from a telemetry blob.

    Picks the telemetry keys that match the dataclass fields; optional fields
    fall back to their defaults. If any REQUIRED field is missing, raises 422
    with the exact list so the caller knows what to send.
    """
    import dataclasses

    fields = dataclasses.fields(feature_cls)
    names = {f.name for f in fields}
    required = {
        f.name
        for f in fields
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    provided = {k: v for k, v in (telemetry or {}).items() if k in names}
    missing = sorted(required - provided.keys())
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required telemetry fields for this model: {missing}",
        )
    return feature_cls(**provided)


@vm_router.post("/models/{model_id}/predict", response_model=VMPredictResponse)
def predict_with_model(
    model_id: UUID,
    body: VMPredictRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Run telemetry through a deployed VM model.

    For ion-implant and RTP models the platform ships real physics-based
    virtual-metrology engines (app.vm.ion_vm / app.vm.rtp_vm); this endpoint
    maps the telemetry blob onto the engine's feature set and returns its
    prediction. For generic trained-ML model_types (xgboost, etc.) the
    artifact loader (deserialize model_uri from object storage) is genuinely
    not implemented yet, so we return an explicit, honest note rather than
    fabricating numbers.
    """
    import dataclasses

    model = (
        db.query(VMModel)
        .filter(
            VMModel.id == model_id,
            VMModel.organization_id == current_user.organization_id,
        )
        .first()
    )
    if not model:
        raise HTTPException(status_code=404, detail="VM model not found")

    if not model.deployed:
        raise HTTPException(
            status_code=409,
            detail="Model is not deployed. POST /models/{id}/deploy first.",
        )

    kind = (model.model_type or "").lower()

    if "ion" in kind:
        from app.vm.ion_vm import IonVirtualMetrologyModel, IonVMFeatures

        features = _build_vm_features(IonVMFeatures, body.telemetry)
        prediction = IonVirtualMetrologyModel(model_version=model.version or "v1.0").predict(
            features
        )
        engine_name = "ion-implant"
    elif "rtp" in kind:
        from app.vm.rtp_vm import RTPVirtualMetrologyModel, RTPVMFeatures

        features = _build_vm_features(RTPVMFeatures, body.telemetry)
        prediction = RTPVirtualMetrologyModel(model_version=model.version or "v1.0").predict(
            features
        )
        engine_name = "RTP"
    else:
        # No physics engine for this model_type, and trained-artifact loading
        # (model_uri -> deserialize -> infer) is not implemented. Be honest
        # rather than returning fabricated numbers.
        return VMPredictResponse(
            model_id=model_id,
            predictions={},
            timestamp=datetime.now(timezone.utc),
            note=(
                f"No virtual-metrology inference engine for model_type "
                f"'{model.model_type}'. Physics VM engines exist for ion-implant "
                "and RTP models; loading a trained ML artifact from model_uri is "
                "not yet implemented (tracked for the storage/data-lifecycle work)."
            ),
        )

    return VMPredictResponse(
        model_id=model_id,
        predictions=dataclasses.asdict(prediction),
        timestamp=datetime.now(timezone.utc),
        note=(
            f"Physics-based virtual-metrology estimate from the {engine_name} VM "
            "engine. The predicted process metrics are first-principles "
            "computations; prediction_confidence and feature_importance are "
            "model-derived heuristics, not the output of a trained ML artifact."
        ),
    )


@vm_router.post("/models/{model_id}/deploy", response_model=VMModelResponse)
def deploy_vm_model(
    model_id: UUID,
    body: VMModelDeployRequest = VMModelDeployRequest(),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Mark a VM model as deployed (or undeployed) for production use.

    **Permissions**: engineer, pi, admin
    """
    model = (
        db.query(VMModel)
        .filter(
            VMModel.id == model_id,
            VMModel.organization_id == current_user.organization_id,
        )
        .first()
    )
    if not model:
        raise HTTPException(status_code=404, detail="VM model not found")

    model.deployed = body.deploy
    if body.deploy:
        model.approved_by = current_user.id
        model.approved_at = datetime.now(timezone.utc)
    else:
        model.approved_by = None
        model.approved_at = None

    db.commit()
    db.refresh(model)
    logger.info(
        "vm.model.deploy model_id=%s deployed=%s by user_id=%s",
        model.id,
        model.deployed,
        current_user.id,
    )
    return model


__all__ = ["spc_router", "vm_router"]

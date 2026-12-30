"""Independent review of an existing CVD simulation draft. No run or device operations."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from typing import Annotated, Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.shared.db.models import AuditLog

from ..models.cvd import CVDProcessMode, CVDRecipe, EnergyMode
from ..schemas.cvd import (
    CVDRecipeApproval,
    CVDRecipeCreate,
    CVDRecipeReview,
    CVDRecipeSchema,
)
from .cvd_queue import _MATERIALS
from .cvd_results import recipe_view


# Draft storage also permits vendor JSON. Review is narrower: require the
# workspace's structured simulation profile, without coercing strings, booleans
# or nulls to numbers. Never replace the source JSON with these projections.
class _Profile(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    # The simulator uses dict.get(key, default). Explicit null would bypass
    # the default even though omitting one of these settings is supported.
    @field_validator(
        "target_temperature_c",
        "target_pressure_pa",
        "rotation_rpm",
        "bias_voltage_v",
        check_fields=False,
    )
    @classmethod
    def supplied_number(cls, value):
        if value is None:
            raise ValueError("Supply a number or omit this setting")
        return value


_Name = Annotated[str, Field(pattern=r"\S")]


class _ZoneTarget(_Profile):
    zone: int = Field(gt=0)
    setpoint_c: float


class _Zone(_ZoneTarget):
    ramp_rate_c_per_min: float = Field(ge=0)


class _Temperature(_Profile):
    zones: list[_Zone] = Field(min_length=1)
    soak_time_s: float = Field(ge=0)


class _Gas(_Profile):
    name: _Name
    mfc_id: _Name
    flow_sccm: float = Field(ge=0)


class _Flows(_Profile):
    gases: list[_Gas] = Field(min_length=1)
    carrier_gas: _Name
    carrier_flow_sccm: float = Field(ge=0)


class _Pressure(_Profile):
    base_pressure_pa: float = Field(ge=0)
    process_pressure_pa: float = Field(gt=0)
    throttle_valve_position_pct: float = Field(ge=0, le=100)


class _Plasma(_Profile):
    rf_power_w: float = Field(gt=0)
    frequency_mhz: float = Field(gt=0)
    bias_voltage_v: float | None = None


class _Step(_Profile):
    name: _Name
    action: Literal[
        "evacuate",
        "pumpdown",
        "ramp_temperature",
        "heat",
        "stabilize",
        "deposit",
        "process",
        "cool",
        "vent",
    ]
    duration_s: float = Field(ge=0)
    target_temperatures: list[_ZoneTarget] = Field(default_factory=list)
    target_temperature_c: float | None = None
    target_pressure_pa: float | None = Field(default=None, ge=0)
    rotation_rpm: float | None = None


class _SimulationProfile(_Profile):
    name: _Name
    version: int = Field(gt=0)
    temperature_profile: _Temperature
    gas_flows: _Flows
    pressure_setpoints: _Pressure
    plasma_settings: _Plasma | None = None
    recipe_steps: list[_Step]


def _validate_snapshot(snapshot: CVDRecipeSchema, mode: CVDProcessMode) -> None:
    # Re-run the create contract too, including non-null targets, consecutive
    # step numbers and bounds, for old or imported rows that predate validation.
    data = snapshot.model_dump()
    CVDRecipeCreate.model_validate(data)
    profile = _SimulationProfile.model_validate(data)
    durations = sum(step.duration_s for step in profile.recipe_steps)
    if not math.isfinite(durations) or durations <= 0:
        raise HTTPException(422, "Enter a positive total step duration before review")
    if snapshot.film_target.strip() not in _MATERIALS.get(
        (mode.pressure_mode, mode.energy_mode), ()
    ):
        raise HTTPException(422, "This mode and film combination has no supported simulation")
    if mode.energy_mode == EnergyMode.PLASMA and not profile.plasma_settings:
        raise HTTPException(422, "Enter plasma power and frequency before review")


def prepare_review(db: Session, recipe_id: UUID, reviewer, *, expected_revision: str | None = None):
    """Load a tenant-bound review. Lock both sources while deciding, never while reading."""
    org = reviewer.organization_id

    def load(model, identifier):
        query = select(model).where(model.id == identifier, model.org_id == org)
        if expected_revision is not None:
            query = query.with_for_update()
        return db.scalar(query.execution_options(populate_existing=True))

    recipe = load(CVDRecipe, recipe_id)
    if recipe is None:
        raise HTTPException(404, "Recipe not found")
    if recipe.status != "draft" or recipe.approved_by_id or recipe.approval_date:
        raise HTTPException(409, "Only an unapproved draft can be reviewed")
    # Authors and anyone who edited this draft need a different reviewer.
    # The scoped audit index covers edits made before review was introduced.
    if recipe.created_by_id == reviewer.id or db.scalar(
        select(AuditLog.id)
        .where(
            AuditLog.organization_id == org,
            AuditLog.resource_type == "cvd_recipes",
            AuditLog.resource_id == recipe.id,
            AuditLog.action == "update:cvd_recipes",
            AuditLog.user_id == reviewer.id,
        )
        .limit(1)
    ):
        raise HTTPException(403, "A different PI or administrator must review this draft")

    mode = load(CVDProcessMode, recipe.process_mode_id)
    if mode is None:
        raise HTTPException(404, "Process mode not found")
    if recipe.custom_metadata is not None and not isinstance(recipe.custom_metadata, dict):
        raise HTTPException(422, "Invalid draft metadata")
    try:
        snapshot = CVDRecipeSchema.model_validate(recipe_view(recipe))
        if snapshot.process_mode is None or snapshot.process_mode.id != mode.id:
            raise HTTPException(409, "Draft mode changed. Reopen the review")
        # Include both the actual nested settings and the mode. An editable
        # version number or a timestamp alone cannot detect every stale form.
        canonical = json.dumps(
            {"reviewer": str(reviewer.id), "recipe": snapshot.model_dump(mode="json")},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        revision = sha256(canonical.encode()).hexdigest()
        if expected_revision is not None and revision != expected_revision:
            raise HTTPException(
                409, "The draft or mode changed. Reopen and review the new revision"
            )
        _validate_snapshot(snapshot, mode)
    except ValidationError as exc:
        location = ".".join(map(str, exc.errors(include_input=False)[0]["loc"]))
        raise HTTPException(422, f"Check {location} before review") from exc
    except (ValueError, OverflowError) as exc:
        raise HTTPException(422, "Invalid simulation profile") from exc
    return recipe, CVDRecipeReview(recipe=snapshot, review_revision=revision)


def approve(db: Session, recipe_id: UUID, reviewer, decision: CVDRecipeApproval) -> CVDRecipeSchema:
    """Persist one decision. The audit listener captures the same transaction's field diff."""
    recipe, snapshot = prepare_review(
        db, recipe_id, reviewer, expected_revision=decision.review_revision
    )
    recipe.status = "approved"
    recipe.approved_by_id = reviewer.id
    recipe.approval_date = datetime.now(timezone.utc)
    recipe.custom_metadata = {
        **(recipe.custom_metadata or {}),
        "simulation_review": {
            "rationale": decision.rationale,
            "revision": snapshot.review_revision,
            "reviewed_updated_at": recipe.updated_at.isoformat() if recipe.updated_at else None,
        },
    }
    # The generic audit diff stringifies JSON columns. Keep a queryable,
    # tenant-bound decision with the same reviewer, instant and revision too.
    db.add(
        AuditLog(
            organization_id=recipe.org_id,
            user_id=reviewer.id,
            resource_type="cvd_recipes",
            resource_id=recipe.id,
            action="approve_simulation:cvd_recipes",
            details={
                "approval_date": recipe.approval_date.isoformat(),
                "approved_revision": snapshot.review_revision,
                "rationale": decision.rationale,
            },
        )
    )
    db.flush()
    db.refresh(recipe)
    return CVDRecipeSchema.model_validate(recipe_view(recipe))

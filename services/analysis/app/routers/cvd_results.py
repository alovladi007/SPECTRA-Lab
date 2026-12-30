"""CVD storage and API translation without SQLAlchemy, Celery or instrument imports."""

from datetime import datetime
from typing import Any
from uuid import UUID

from ..schemas.cvd import CVDRecipeCreate, CVDRecipeUpdate


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def instrument_status(value: Any) -> str:
    """The registry may contain an enum, a serialized status, or no status."""
    name = getattr(value, "value", value)
    return name if name in ("online", "offline", "maintenance", "error") else "unknown"


def inactive_tool_state(value: Any) -> str:
    status = instrument_status(value)
    return "IDLE" if status == "online" else status.upper()


_RECIPE_FIELDS = (
    "name",
    "film_target",
    "temperature_profile",
    "gas_flows",
    "pressure_setpoints",
    "plasma_settings",
    "recipe_steps",
    "thickness_target_nm",
    "uniformity_target_pct",
    "version",
)


def recipe_values(
    request: CVDRecipeCreate | CVDRecipeUpdate,
    *,
    org_id: UUID,
    user_id: UUID,
    existing: Any = None,
) -> dict:
    """Map writable fields without accepting identity or approval from the client."""
    values = request.model_dump(exclude_unset=existing is not None)
    if existing is None:
        # Leave approval fields unset. The ORM creates a draft.
        changes = {
            "org_id": org_id,
            "created_by_id": user_id,
            "process_mode_id": values["process_mode_id"],
        }
    else:
        if existing.org_id != org_id or existing.status != "draft":
            raise PermissionError("Only draft recipes can be edited")
        # Validate the merged recipe, including required fields and step ordering,
        # without rewriting unchanged settings or resetting omitted fields.
        if values.get("tags", []) is None:
            values["tags"] = []
        CVDRecipeCreate.model_validate(
            {
                **{key: getattr(existing, key) for key in _RECIPE_FIELDS},
                "process_mode_id": existing.process_mode_id,
                **values,
            }
        )
        changes = {}
    changes.update({key: values[key] for key in _RECIPE_FIELDS if key in values})
    extras = {key: values[key] for key in ("description", "tags") if key in values}
    if extras:
        metadata = existing.custom_metadata if existing is not None else None
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Existing recipe metadata is not an object")
        changes["custom_metadata"] = {**(metadata or {}), **extras}
    return changes


def recipe_view(recipe: Any) -> dict:
    metadata = _mapping(recipe.custom_metadata)
    approved = recipe.status == "approved"
    review = _mapping(metadata.get("simulation_review")) if approved else {}
    rationale = review.get("rationale")
    revision = review.get("revision")
    tags = metadata.get("tags")
    description = metadata.get("description")
    mode = getattr(recipe, "process_mode", None)
    if mode is not None and mode.org_id != recipe.org_id:
        mode = None
    return {
        **{key: getattr(recipe, key) for key in _RECIPE_FIELDS},
        "id": recipe.id,
        "process_mode_id": recipe.process_mode_id,
        "org_id": recipe.org_id,
        "created_at": recipe.created_at,
        "updated_at": recipe.updated_at,
        "created_by_id": recipe.created_by_id,
        "status": recipe.status,
        "is_active": approved,
        "approved_by_id": getattr(recipe, "approved_by_id", None) if approved else None,
        "approval_date": getattr(recipe, "approval_date", None) if approved else None,
        "approval_rationale": rationale if isinstance(rationale, str) else None,
        "approved_revision": revision if isinstance(revision, str) else None,
        "description": description if isinstance(description, str) else None,
        "tags": tags if isinstance(tags, list) and all(isinstance(t, str) for t in tags) else [],
        "process_mode": mode,
        "process_mode_name": mode.name if mode is not None else None,
    }


def run_view(run: Any, *, related: bool = True) -> dict:
    """Restore the exact run-level fields stored by _cvd_run_payload.

    Do not expose arbitrary run metadata, simulation internals or storage keys.
    A legacy single wafer belongs to the run. It does not identify a result.
    """
    metadata = _mapping(run.custom_metadata)
    wafers = metadata.get("wafer_ids")
    if not isinstance(wafers, list) or not all(isinstance(w, str) for w in wafers):
        wafers = []
    if not wafers and getattr(run, "wafer_id", None) is not None:
        wafers = [str(run.wafer_id)]
    data = {
        name: getattr(run, name, None)
        for name in (
            "id",
            "cvd_recipe_id",
            "process_mode_id",
            "instrument_id",
            "org_id",
            "operator_id",
            "status",
            "run_number",
            "start_time",
            "end_time",
            "duration_seconds",
            "job_progress",
            "created_at",
            "error_code",
            "error_message",
        )
    }
    data["wafer_ids"] = wafers
    for name in ("lot_id", "notes", "actual_temperature_c", "actual_pressure_pa", "actual_time_s"):
        data[name] = metadata.get(name)
    if related:
        mode = getattr(run, "process_mode", None)
        if mode is not None and mode.org_id == run.org_id:
            data["process_mode"] = mode
        recipe = getattr(run, "recipe", None)
        if recipe is not None and recipe.org_id == run.org_id:
            nested = getattr(recipe, "process_mode", None)
            if nested is None or nested.org_id == run.org_id:
                data["recipe"] = recipe_view(recipe)
    return data


# Field names shared by the input, output and persisted result.
_DIRECT = (
    "thickness_std_nm",
    "thickness_map",
    "refractive_index",
    "composition",
    "adhesion_score",
    "adhesion_test_method",
)
_VM = ("vm_predicted_thickness_nm", "vm_confidence")
_CONTEXT = ("wafer_id", "measurement_timestamp", "pass_fail", "defect_count")


def submitted_result(
    result: Any,
    run: Any,
    *,
    result_id: UUID,
    org_id: UUID,
    user_id: UUID,
    recipe: Any = None,
) -> tuple[dict, dict]:
    """Prepare the single result row and a replacement for the run's JSONB."""
    if run.id != result.run_id or run.org_id != org_id:
        raise ValueError("Run does not belong to this submission")
    material = result.film_material
    if material is None:
        # Older clients did not submit a film. Only use the registered recipe
        # for this run, never a simulator default or a guessed material.
        if recipe is None or recipe.id != run.cvd_recipe_id or recipe.org_id != org_id:
            raise ValueError("Supply the film material for this run")
        material = recipe.film_target or recipe.film_material
    if not material or not material.strip():
        raise ValueError("Supply the film material for this run")
    if run.custom_metadata is not None and not isinstance(run.custom_metadata, dict):
        raise ValueError("The run cannot store result provenance")
    values = result.model_dump(mode="json", exclude_none=True)
    columns = {
        "id": result_id,
        "cvd_run_id": run.id,
        "org_id": org_id,
        "film_material": material,
        "thickness_mean_nm": result.thickness_nm,
        "thickness_uniformity_pct": result.uniformity_pct,
        "stress_mpa": result.stress_mpa,
        "vm_predictions": {k: values[k] for k in _VM if k in values} or None,
        **{k: values[k] for k in _DIRECT if k in values},
    }
    provenance = {
        "source": "submitted",
        "result_id": str(result_id),
        "submitted_by": str(user_id),
        "film_material_source": "submitted" if result.film_material else "recipe",
        **{k: values[k] for k in _CONTEXT if k in values},
    }
    return columns, {**(run.custom_metadata or {}), "result_provenance": provenance}


def result_view(row: Any, run: Any) -> dict:
    """Only accept run metadata that explicitly identifies this result row."""
    if run.id != row.cvd_run_id or run.org_id != row.org_id:
        raise ValueError("Inconsistent CVD run and result")
    provenance = _mapping(_mapping(run.custom_metadata).get("result_provenance"))
    if provenance.get("result_id") != str(row.id):
        provenance = {}
    source = provenance.get("source")
    if source not in ("submitted", "simulated"):
        source = "unspecified"
    timestamp = provenance.get("measurement_timestamp")
    try:
        measured = datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else None
    except ValueError:
        measured = None
    predictions = _mapping(getattr(row, "vm_predictions", None))
    stress = getattr(row, "stress_mpa", None)
    return {
        "id": row.id,
        "run_id": row.cvd_run_id,
        "film_material": row.film_material,
        "source": source,
        "wafer_id": provenance.get("wafer_id"),
        "measurement_timestamp": measured,
        "thickness_nm": row.thickness_mean_nm,
        "uniformity_pct": row.thickness_uniformity_pct,
        **{k: getattr(row, k, None) for k in _DIRECT},
        "stress_mpa": stress if stress is not None else getattr(row, "stress_mpa_mean", None),
        "pass_fail": provenance.get("pass_fail"),
        "defect_count": provenance.get("defect_count"),
        **{k: predictions.get(k) for k in _VM},
        "created_at": row.created_at,
        "updated_at": getattr(row, "updated_at", None),
        "run": run_view(run, related=False),
    }

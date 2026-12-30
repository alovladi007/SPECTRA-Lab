"""Pure storage-contract checks. Never import the ORM, router or worker here."""

from datetime import datetime, timezone
from enum import Enum
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.routers.cvd_results import (
    inactive_tool_state,
    instrument_status,
    recipe_values,
    recipe_view,
    result_view,
    run_view,
    submitted_result,
)
from app.schemas.cvd import (
    CVDRecipeCreate,
    CVDRecipeSchema,
    CVDRecipeUpdate,
    CVDResultCreate,
    CVDResultSchema,
    CVDRunSchema,
)


CREATED = datetime(2025, 2, 28, 10, 23, tzinfo=timezone.utc)


def run(**values):
    fields = dict(
        id=uuid4(),
        cvd_recipe_id=uuid4(),
        process_mode_id=uuid4(),
        instrument_id=uuid4(),
        org_id=uuid4(),
        operator_id=uuid4(),
        status="succeeded",
        run_number="TEST-123",
        created_at=CREATED,
        job_progress=0.0,
        custom_metadata=None,
    )
    return SimpleNamespace(**{**fields, **values})


def stored(r, **values):
    return SimpleNamespace(
        **{
            "id": uuid4(),
            "cvd_run_id": r.id,
            "org_id": r.org_id,
            "film_material": "SiN",
            "thickness_mean_nm": None,
            "thickness_uniformity_pct": None,
            "created_at": CREATED,
            **values,
        }
    )


def submit(r, data, **options):
    identity = {"result_id": uuid4(), "user_id": uuid4(), "org_id": r.org_id, **options}
    body = CVDResultCreate.model_validate({"run_id": r.id, **data})
    return submitted_result(body, r, **identity)


def test_submitted_result_round_trip_preserves_observations_and_auth_identity():
    original = {"lot_id": "L-17", "wafer_ids": ["W1", "W2"], "notes": "operator notes"}
    r = run(custom_metadata=original)
    result_id, user_id = uuid4(), uuid4()
    submitted = {
        "film_material": "Si3N4",
        "wafer_id": "W1",
        "measurement_timestamp": "2025-02-22T12:30:00+05:30",
        "thickness_nm": 23.5,
        "thickness_std_nm": 0.0,
        "uniformity_pct": 0.0,
        "thickness_map": {"points": [{"x": 0, "y": 0, "thickness_nm": 22.56}]},
        "stress_mpa": -34,
        "refractive_index": 1.95,
        "composition": {"Si": 0.5, "N": 0.5},
        "adhesion_score": 0,
        "adhesion_test_method": "tape_test",
        "pass_fail": False,
        "defect_count": 0,
        "vm_predicted_thickness_nm": 24.1,
        "vm_confidence": 0.0,
    }
    payload, metadata = submit(
        r,
        {**submitted, "org_id": uuid4(), "organization_id": uuid4(), "submitted_by": uuid4()},
        result_id=result_id,
        user_id=user_id,
    )
    assert set(payload) == {
        "id",
        "cvd_run_id",
        "org_id",
        "film_material",
        "thickness_mean_nm",
        "thickness_std_nm",
        "thickness_uniformity_pct",
        "thickness_map",
        "stress_mpa",
        "refractive_index",
        "composition",
        "adhesion_score",
        "adhesion_test_method",
        "vm_predictions",
    }
    assert payload["id"] == result_id
    assert payload["org_id"] == r.org_id
    assert payload["cvd_run_id"] == r.id
    assert payload["thickness_mean_nm"] == 23.5
    assert payload["thickness_uniformity_pct"] == 0
    assert "result_provenance" not in original
    assert metadata["notes"] == original["notes"]
    assert metadata["result_provenance"]["result_id"] == str(result_id)
    assert metadata["result_provenance"]["submitted_by"] == str(user_id)
    assert metadata["result_provenance"]["film_material_source"] == "submitted"
    r.custom_metadata = metadata
    response = CVDResultSchema.model_validate(result_view(stored(r, **payload), r))
    assert response.source == "submitted"
    assert response.run_id == r.id
    assert response.updated_at is None
    exported = response.model_dump(mode="json")
    assert {k: exported[k] for k in submitted} == submitted
    assert "result_provenance" not in exported["run"]


def test_legacy_submission_uses_only_its_registered_recipe_and_no_default_metrics():
    r = run()
    recipe = SimpleNamespace(
        id=r.cvd_recipe_id, org_id=r.org_id, film_target="TiN", film_material=None
    )
    payload, metadata = submit(r, {"adhesion_score": 23.0}, recipe=recipe)
    assert payload["film_material"] == "TiN"
    assert metadata["result_provenance"]["film_material_source"] == "recipe"
    assert payload["vm_predictions"] is None
    r.custom_metadata = metadata
    view = CVDResultSchema.model_validate(result_view(stored(r, **payload), r))
    for key in (
        "wafer_id",
        "thickness_nm",
        "uniformity_pct",
        "stress_mpa",
        "measurement_timestamp",
        "defect_count",
        "pass_fail",
        "vm_confidence",
    ):
        assert getattr(view, key) is None
    recipe.film_target = None
    recipe.film_material = "GaN"
    assert submit(r, {"stress_mpa": 0}, recipe=recipe)[0]["film_material"] == "GaN"
    recipe.film_material = None
    with pytest.raises(ValueError, match="film material"):
        submit(r, {"stress_mpa": 0}, recipe=recipe)
    with pytest.raises(ValueError, match="film material"):
        submit(r, {"stress_mpa": 0})


def test_mismatched_run_recipe_and_org_are_rejected():
    r = run()
    for change in ({"org_id": uuid4()}, {"id": uuid4()}):
        recipe = SimpleNamespace(
            **{
                "id": r.cvd_recipe_id,
                "org_id": r.org_id,
                "film_target": "GaN",
                "film_material": None,
                **change,
            }
        )
        with pytest.raises(ValueError):
            submit(r, {"stress_mpa": 0}, recipe=recipe)
    with pytest.raises(ValueError):
        submit(r, {"stress_mpa": 0, "film_material": "GaN"}, org_id=uuid4())
    with pytest.raises(ValueError):
        submit(r, {"stress_mpa": 0, "run_id": uuid4(), "film_material": "Si"})
    for values in ({"org_id": uuid4()}, {"cvd_run_id": uuid4()}):
        with pytest.raises(ValueError):
            result_view(stored(r, **values), r)
    r.custom_metadata = ["legacy"]
    with pytest.raises(ValueError, match="provenance"):
        submit(r, {"stress_mpa": 0, "film_material": "Si"})


@pytest.mark.parametrize(
    "values",
    [
        {"source": "simulated"},
        {"source": "unspecified"},
        {"source": "measured"},
        {"adhesion_score": -1},
        {"adhesion_score": 101},
        {"thickness_nm": -1},
        {"defect_count": -1},
        {"uniformity_pct": 101},
        {"film_material": "  "},
        {"stress_mpa": float("inf")},
        {"vm_confidence": float("nan")},
    ],
)
def test_invalid_or_misattributed_submissions(values):
    with pytest.raises(ValidationError):
        CVDResultCreate(run_id=uuid4(), **values)


def test_untagged_history_does_not_inherit_run_time_wafer_or_quality_flags():
    r = run(
        wafer_id=uuid4(),
        end_time=CREATED,
        custom_metadata={"wafer_ids": ["W1"], "pass_fail": True, "source": "simulated"},
    )
    row = stored(
        r,
        thickness_mean_nm=0.0,
        thickness_uniformity_pct=99.2,
        stress_mpa_mean=-12.5,
        adhesion_score=0.0,
        adhesion_test_method="scratch_test",
        adhesion_test_date=CREATED,
        defect_density_per_cm2=9.0,
        vm_predictions={"unrelated": 75},
    )
    view = CVDResultSchema.model_validate(result_view(row, r))
    assert view.source == "unspecified"
    assert view.wafer_id is None
    assert view.pass_fail is None
    assert view.defect_count is None
    assert view.vm_predicted_thickness_nm is None
    assert view.measurement_timestamp is None
    assert view.thickness_nm == 0
    assert view.uniformity_pct == 99.2
    assert view.stress_mpa == -12.5
    assert view.adhesion_score == 0
    assert view.adhesion_test_method == "scratch_test"
    row.stress_mpa = 0.0
    assert result_view(row, r)["stress_mpa"] == 0


def test_explicit_result_id_binds_simulator_marker_and_excludes_stale_metadata():
    r = run()
    row = stored(r)
    r.custom_metadata = {
        "result_provenance": {
            "result_id": str(uuid4()),
            "source": "submitted",
            "wafer_id": "W2",
            "measurement_timestamp": CREATED.isoformat(),
            "defect_count": 7,
        }
    }
    view = result_view(row, r)
    assert view["source"] == "unspecified"
    assert all(view[k] is None for k in ("wafer_id", "measurement_timestamp", "defect_count"))
    r.custom_metadata["result_provenance"] = {"result_id": str(row.id), "source": "simulated"}
    tagged = CVDResultSchema.model_validate(result_view(row, r))
    assert tagged.source == "simulated"
    assert tagged.measurement_timestamp is None
    r.custom_metadata["result_provenance"]["source"] = "unknown"
    assert result_view(row, r)["source"] == "unspecified"


def test_run_exposes_only_named_fields_and_filters_foreign_relations():
    fields = {
        "lot_id": "lot-1",
        "wafer_ids": ["wafer-1", "wafer-2"],
        "notes": "test",
        "actual_temperature_c": 0.0,
        "actual_time_s": 15.5,
        "actual_pressure_pa": 95.3,
    }
    r = run(
        custom_metadata={**fields, "private": "internal", "org_id": str(uuid4())},
        recipe=SimpleNamespace(org_id=uuid4()),
        process_mode=SimpleNamespace(org_id=uuid4()),
        error_code="E1",
        error_message="failed",
        run_number="X" * 100,
    )
    result = CVDRunSchema.model_validate(run_view(r))
    out = result.model_dump()
    assert result.org_id == r.org_id
    assert {k: out[k] for k in fields} == fields
    assert result.job_progress == 0
    assert result.error_code == "E1"
    assert result.recipe is None and result.process_mode is None
    assert "private" not in out and "custom_metadata" not in out
    r.recipe.org_id = r.org_id
    r.recipe.process_mode = SimpleNamespace(org_id=uuid4())
    assert "recipe" not in run_view(r)
    r.custom_metadata = None
    r.wafer_id = uuid4()
    assert run_view(r)["wafer_ids"] == [str(r.wafer_id)]
    assert run_view(r)["actual_time_s"] is None


class RegistryStatus(str, Enum):
    ONLINE = "online"
    OFFLINE = "offline"


@pytest.mark.parametrize(
    ("value", "status", "state"),
    [
        (RegistryStatus.ONLINE, "online", "IDLE"),
        (RegistryStatus.OFFLINE, "offline", "OFFLINE"),
        ("maintenance", "maintenance", "MAINTENANCE"),
        ("error", "error", "ERROR"),
        (None, "unknown", "UNKNOWN"),
        ("unexpected", "unknown", "UNKNOWN"),
    ],
)
def test_only_explicit_online_status_permits_idle(value, status, state):
    assert instrument_status(value) == status
    assert inactive_tool_state(value) == state


def recipe_input(**changes):
    return {
        "name": "Metrology fixture",
        "process_mode_id": uuid4(),
        "film_target": "SiN",
        "thickness_target_nm": 15,
        "uniformity_target_pct": 98,
        "temperature_profile": {},
        "gas_flows": {},
        "pressure_setpoints": {},
        "recipe_steps": [{"step": 1}],
        **changes,
    }


def draft(**changes):
    org_id, user_id = uuid4(), uuid4()
    values = recipe_values(
        CVDRecipeCreate.model_validate(recipe_input(**changes)),
        org_id=org_id,
        user_id=user_id,
    )
    assert "status" not in values
    assert "description" not in values
    assert "tags" not in values
    return SimpleNamespace(
        **values,
        id=uuid4(),
        status="draft",
        created_at=CREATED,
        updated_at=None,
        process_mode=SimpleNamespace(
            id=values["process_mode_id"],
            org_id=org_id,
            name="Fixture mode",
            pressure_mode="LPCVD",
            energy_mode="thermal",
            reactor_type="hot_wall",
            chemistry_type="standard",
            capabilities=None,
            created_at=CREATED,
        ),
    )


def patch(recipe, **changes):
    return recipe_values(
        CVDRecipeUpdate.model_validate(changes),
        existing=recipe,
        org_id=recipe.org_id,
        user_id=uuid4(),
    )


def test_recipe_creation_ignores_org_author_and_approval_fields_from_payload():
    org_id, user_id = uuid4(), uuid4()
    parsed = CVDRecipeCreate.model_validate(
        recipe_input(
            org_id=uuid4(),
            created_by_id=uuid4(),
            status="approved",
            is_active=True,
            approval_date=CREATED,
            approved_by_id=uuid4(),
            tags=["new"],
            description="description",
            custom_metadata={"hidden": 1},
        )
    )
    fields = recipe_values(parsed, org_id=org_id, user_id=user_id)
    assert fields["org_id"] == org_id
    assert fields["created_by_id"] == user_id
    assert fields["custom_metadata"] == {"description": "description", "tags": ["new"]}
    assert set(fields).isdisjoint({"status", "is_active", "approval_date", "approved_by_id"})
    body = recipe_input()
    del body["uniformity_target_pct"]
    with pytest.raises(ValidationError):
        CVDRecipeCreate.model_validate(body)


def test_recipe_metadata_round_trip_patch_and_run_projection():
    recipe = draft(description="before", tags=["keep"])
    recipe.custom_metadata["other"] = {"approved_by_operator": False}
    changes = patch(
        recipe,
        description="after",
        name="Renamed",
        status="approved",
        process_mode_id=uuid4(),
        org_id=uuid4(),
        created_by_id=uuid4(),
    )
    assert set(changes) == {"custom_metadata", "name"}
    assert recipe.custom_metadata["description"] == "before"
    assert changes["custom_metadata"] == {
        "description": "after",
        "tags": ["keep"],
        "other": {"approved_by_operator": False},
    }
    recipe.__dict__.update(changes)
    exposed = CVDRecipeSchema.model_validate(recipe_view(recipe))
    assert exposed.name == "Renamed"
    assert exposed.status == "draft" and not exposed.is_active
    assert exposed.process_mode_name == exposed.process_mode.name == "Fixture mode"
    assert exposed.process_mode.capabilities == {}
    assert exposed.tags == ["keep"] and exposed.description == "after"
    assert "custom_metadata" not in exposed.model_dump()
    assert patch(recipe, thickness_target_nm=19) == {"thickness_target_nm": 19}
    assert patch(recipe, description=None, tags=None) == {
        "custom_metadata": {
            "description": None,
            "tags": [],
            "other": {"approved_by_operator": False},
        }
    }
    r = run(org_id=recipe.org_id, recipe=recipe, process_mode=recipe.process_mode)
    assert CVDRunSchema.model_validate(run_view(r)).recipe == exposed
    recipe.process_mode.org_id = uuid4()
    assert recipe_view(recipe)["process_mode"] is None
    assert recipe_view(recipe)["process_mode_name"] is None


@pytest.mark.parametrize("status", ["approved", "deprecated", "archived"])
def test_non_draft_recipes_cannot_be_patched(status):
    recipe = draft()
    recipe.status = status
    assert recipe_view(recipe)["is_active"] == (status == "approved")
    with pytest.raises(PermissionError):
        patch(recipe, description="changed", status="draft")
    assert recipe.status == status


def test_recipe_patch_requires_matching_org_and_valid_merged_state():
    recipe = draft()
    with pytest.raises(PermissionError):
        recipe_values(
            CVDRecipeUpdate(name="Changed"), existing=recipe, org_id=uuid4(), user_id=uuid4()
        )
    for values in (
        {"thickness_target_nm": None},
        {"uniformity_target_pct": 101},
        {"name": ""},
        {"recipe_steps": []},
        {"recipe_steps": [{"step": 2}, {"step": 1}]},
    ):
        with pytest.raises(ValidationError):
            patch(recipe, **values)
    recipe.custom_metadata = ["legacy"]
    with pytest.raises(ValueError, match="metadata"):
        patch(recipe, tags=["new"])


@pytest.mark.parametrize(
    "steps",
    [
        [{}],
        [{"step": True}],
        [{"step": 0}],
        [{"step": 2}],
        [{"step": 1}, {"step": "2"}],
        [{"step": 1}, {"step": 1}],
        [{"step": 1}, {"step": 3}],
    ],
)
def test_writable_steps_are_consecutive_integers(steps):
    with pytest.raises(ValidationError, match="consecutively"):
        CVDRecipeCreate.model_validate(recipe_input(recipe_steps=steps))
    with pytest.raises(ValidationError, match="consecutively"):
        owner = draft()
        recipe_values(
            CVDRecipeUpdate(recipe_steps=steps),
            existing=owner,
            org_id=owner.org_id,
            user_id=owner.created_by_id,
        )


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"film_material": "Si"},
        {"measurement_timestamp": CREATED},
        {"vm_predicted_thickness_nm": 44},
        {"composition": {}, "thickness_map": {}},
    ],
)
def test_empty_results_cannot_occupy_the_single_slot(values):
    with pytest.raises(ValidationError, match="observation"):
        CVDResultCreate(run_id=uuid4(), **values)
    for single in ({"pass_fail": False}, {"defect_count": 0}, {"stress_mpa": 0}):
        CVDResultCreate(run_id=uuid4(), **single)


@pytest.mark.parametrize(
    "changes",
    [
        {"actual_time_s": -1},
        {"actual_pressure_pa": -1},
        {"start_time": CREATED},
        {"end_time": CREATED},
        {"status": "succeeded"},
        {"duration_seconds": 1},
        {"actual_temperature_c": float("inf")},
        {"custom_metadata": {}},
    ],
)
def test_run_patch_cannot_change_lifecycle_or_invalid_metadata(changes):
    from app.schemas.cvd import CVDRunUpdate

    with pytest.raises(ValidationError):
        CVDRunUpdate.model_validate(changes)
    CVDRunUpdate(actual_time_s=0, actual_pressure_pa=0, notes="record")


def test_consistent_spc_flags_and_finite_telemetry():
    from app.schemas.cvd import CVDSPCPointCreate, CVDTelemetryCreate

    with pytest.raises(ValidationError, match="out-of-control"):
        CVDSPCPointCreate(
            value=0,
            series_id=uuid4(),
            timestamp=CREATED,
            violation_rules=["one"],
            out_of_control=False,
        )
    with pytest.raises(ValidationError):
        CVDTelemetryCreate(cvd_run_id=uuid4(), ts=CREATED, rf_power_w=float("nan"))

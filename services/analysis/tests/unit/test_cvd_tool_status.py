"""Unit tests for the CVD recipe → simulator-params helper (Phase 2).

The tool-status ENDPOINT and the websocket can't be exercised on SQLite —
the CVD models use raw postgresql UUID/JSONB types that SQLite can't
compile — so those paths are verified live against Postgres (see the PR).
What we CAN test in CI without a DB is the pure recipe→params extraction
helper, the substance of the websocket fix (it replaced a hardcoded recipe).

The helper is duck-typed, so these tests use a lightweight stand-in object
rather than the real CVDRecipe ORM model on purpose: importing
`app.models.cvd` registers the CVD tables (raw JSONB/UUID) on the shared
SQLAlchemy metadata, which then breaks other tests that do
`Base.metadata.create_all()` on SQLite. The standalone helper module pulls
in no models, so this test stays metadata-clean.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.routers.cvd_recipe_params import _DEFAULT_SIM_RECIPE, _recipe_params_for_simulator


def _recipe(**kwargs):
    """A duck-typed stand-in for CVDRecipe with the fields the helper reads."""
    fields = {
        "temperature_profile": None,
        "pressure_setpoints": None,
        "gas_flows": None,
        "plasma_settings": None,
    }
    fields.update(kwargs)
    return SimpleNamespace(**fields)


def test_no_recipe_falls_back_to_defaults():
    assert _recipe_params_for_simulator(None) == _DEFAULT_SIM_RECIPE


def test_extracts_real_recipe_fields():
    recipe = _recipe(
        temperature_profile={
            "zones": [{"zone": 1, "setpoint_c": 700}, {"zone": 2, "setpoint_c": 720}]
        },
        pressure_setpoints={"setpoint_torr": 150.0},
        gas_flows={"SiH4": 80.0, "NH3": 40.0},
        plasma_settings={"rf_power_w": 300.0},
    )
    params = _recipe_params_for_simulator(recipe)
    assert params["temperature_c"] == 710.0  # mean of the zone setpoints
    assert params["pressure_torr"] == 150.0
    assert params["gas_flows_sccm"] == {"SiH4": 80.0, "NH3": 40.0}
    assert params["rf_power_w"] == 300.0


def test_partial_recipe_fills_gaps_with_defaults():
    recipe = _recipe(
        temperature_profile={"setpoint_c": 650},  # top-level form
        pressure_setpoints={},
        gas_flows={},
        plasma_settings=None,  # thermal recipe, no RF
    )
    params = _recipe_params_for_simulator(recipe)
    assert params["temperature_c"] == 650.0
    # Missing fields fall back, not crash.
    assert params["pressure_torr"] == _DEFAULT_SIM_RECIPE["pressure_torr"]
    assert params["rf_power_w"] == _DEFAULT_SIM_RECIPE["rf_power_w"]
    assert params["gas_flows_sccm"] == _DEFAULT_SIM_RECIPE["gas_flows_sccm"]


def test_pressure_falls_back_to_first_numeric_when_unnamed():
    recipe = _recipe(
        temperature_profile={},
        pressure_setpoints={"chamber": 90.0, "label": "x"},  # no known key
        gas_flows={"Ar": 100.0},
        plasma_settings={},
    )
    params = _recipe_params_for_simulator(recipe)
    assert params["pressure_torr"] == 90.0  # first numeric value
    assert params["gas_flows_sccm"] == {"Ar": 100.0}

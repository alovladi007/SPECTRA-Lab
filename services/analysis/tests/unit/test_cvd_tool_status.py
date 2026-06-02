"""Unit tests for the CVD tool-status + recipe de-faking (Phase 2).

The tool-status ENDPOINT and the websocket can't be exercised on SQLite —
the CVD models use raw postgresql UUID/JSONB types that SQLite can't
compile — so those paths are verified live against Postgres (see the PR).
What we CAN test in CI without a DB is the pure recipe→simulator-params
extraction helper, which is the substance of the websocket fix (it
replaced a fully hardcoded recipe).
"""

from __future__ import annotations

# Import the pure helper from its standalone module — NOT from routers/cvd.py,
# which pulls in app.tasks.cvd_tasks → celery (an undeclared dep absent from
# the CI unit env). app.models.cvd is celery-free.
from app.models.cvd import CVDRecipe
from app.routers.cvd_recipe_params import _DEFAULT_SIM_RECIPE, _recipe_params_for_simulator


def test_no_recipe_falls_back_to_defaults():
    assert _recipe_params_for_simulator(None) == _DEFAULT_SIM_RECIPE


def test_extracts_real_recipe_fields():
    # Transient ORM object (never added to a session) — we only read attrs.
    recipe = CVDRecipe(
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
    recipe = CVDRecipe(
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
    recipe = CVDRecipe(
        temperature_profile={},
        pressure_setpoints={"chamber": 90.0, "label": "x"},  # no known key
        gas_flows={"Ar": 100.0},
        plasma_settings={},
    )
    params = _recipe_params_for_simulator(recipe)
    assert params["pressure_torr"] == 90.0  # first numeric value
    assert params["gas_flows_sccm"] == {"Ar": 100.0}

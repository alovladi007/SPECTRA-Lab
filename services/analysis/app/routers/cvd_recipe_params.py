"""Pure recipe → HIL-simulator parameter mapping for the CVD telemetry stream.

Deliberately standalone (no Celery / task-queue / DB-session imports) so it
can be imported and unit-tested without dragging in routers/cvd.py's heavy
chain (which imports app.tasks.cvd_tasks → celery). The websocket in
routers/cvd.py imports the two names below.
"""

from typing import Any, Optional

_DEFAULT_SIM_RECIPE = {
    "temperature_c": 650.0,
    "pressure_torr": 100.0,
    "gas_flows_sccm": {"SiH4": 50.0, "N2": 1000.0},
    "rf_power_w": 500.0,
    "duration_min": 60.0,
}


def _recipe_params_for_simulator(recipe: Optional[Any]) -> dict:
    """Map a stored CVDRecipe onto the flat parameter dict the HIL simulator's
    ``start_deposition()`` expects.

    Duck-typed (reads ``recipe.temperature_profile`` etc.) so it needs no
    model import. Defensive by design: any field absent from the recipe (or
    no recipe at all) falls back to a safe default, so the telemetry stream
    still starts. Replaces the previously fully-hardcoded recipe.
    """
    params = dict(_DEFAULT_SIM_RECIPE)
    if recipe is None:
        return params

    # temperature_profile: {"zones": [{"setpoint_c": 650, ...}, ...]} or a
    # top-level setpoint_c. Use the mean zone setpoint.
    tp = recipe.temperature_profile or {}
    zones = tp.get("zones") if isinstance(tp, dict) else None
    setpoints = (
        [
            z["setpoint_c"]
            for z in zones
            if isinstance(z, dict) and isinstance(z.get("setpoint_c"), (int, float))
        ]
        if isinstance(zones, list)
        else []
    )
    if setpoints:
        params["temperature_c"] = float(sum(setpoints) / len(setpoints))
    elif isinstance(tp, dict) and isinstance(tp.get("setpoint_c"), (int, float)):
        params["temperature_c"] = float(tp["setpoint_c"])

    # pressure_setpoints: a dict — prefer a named key, else the first number.
    ps = recipe.pressure_setpoints or {}
    if isinstance(ps, dict):
        named = next(
            (
                ps[k]
                for k in ("setpoint_torr", "target_torr", "pressure_torr")
                if isinstance(ps.get(k), (int, float))
            ),
            None,
        )
        if named is not None:
            params["pressure_torr"] = float(named)
        else:
            nums = [v for v in ps.values() if isinstance(v, (int, float))]
            if nums:
                params["pressure_torr"] = float(nums[0])

    # gas_flows is already {gas: sccm}.
    if isinstance(recipe.gas_flows, dict) and recipe.gas_flows:
        params["gas_flows_sccm"] = recipe.gas_flows

    # plasma_settings carries RF power for PECVD recipes.
    plasma = recipe.plasma_settings or {}
    if isinstance(plasma, dict):
        rf = next(
            (
                plasma[k]
                for k in ("rf_power_w", "power_w", "rf_power")
                if isinstance(plasma.get(k), (int, float))
            ),
            None,
        )
        if rf is not None:
            params["rf_power_w"] = float(rf)

    return params

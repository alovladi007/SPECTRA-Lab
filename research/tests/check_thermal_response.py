"""Replay thermal transitions in the local model at the native integration step.

The accelerated soak test polls on wall time. To diagnose peaks that it can
miss or misattribute, this diagnostic advances the model by exactly one tick
per reading. It loads only the simulator and never dispatches a recipe.
"""

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


async def replay():
    sys.path.insert(0, str(ROOT / "services/process_control"))
    from app.drivers.rtp_driver import AmbientGas, GasFlowParameters
    from app.simulators.rtp_hil import RTPHILDriver

    driver = RTPHILDriver(
        equipment_id="LOCAL-THERMAL-REPLAY",
        num_zones=4,
        random_seed=42,
        simulation_timestep_s=0.1,
    )
    await driver.connect()
    try:
        await driver.initialize()
        await driver.set_gas_flow(
            GasFlowParameters(
                gas_type=AmbientGas.NITROGEN, flow_rate_sccm=5000, chamber_pressure_torr=760
            )
        )
        await driver.set_emissivity(0.65)
        results = []
        plant = driver.thermal_plant
        for target in (400, 800, 1000, 600) * 2:
            initial = plant.wafer_temp_C
            direction = 1 if target > initial else -1
            await driver.set_target_temperature(target, ramp_rate_C_per_s=100)
            peaks = []
            for _ in range(500):
                driver.step(0.1)
                peaks.append(direction * (plant.pyrometer_temp_C - target))
            excursion = max(0.0, max(peaks))
            results.append(
                {
                    "start_C": round(initial, 3),
                    "target_C": target,
                    "direction": "heating" if direction == 1 else "cooling",
                    "peak_beyond_target_C": round(excursion, 3),
                    "peak_percent_of_target": 100 * excursion / target,
                }
            )
        return results
    finally:
        await driver.shutdown()
        await driver.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enforce", action="store_true", help="Fail at the soak test peak limit")
    args = parser.parse_args()
    rows = asyncio.run(replay())
    print(json.dumps({"simulation_only": True, "window_s": 50, "step_s": 0.1, "steps": rows}))
    if args.enforce and any(row["peak_percent_of_target"] >= 10 for row in rows):
        parser.exit(1, "Thermal model exceeded the 10 percent peak limit\n")

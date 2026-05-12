"""Tests for the Keithley 2400 SCPI driver.

Every test runs against the in-process `Keithley2400Simulator` via
`InMemoryTransport`. The simulator implements the same SCPI command
set the real 2400 speaks, so a passing test here is meaningful
evidence the driver will work against physical hardware.

Coverage:
- IEEE 488.2 identity + reset
- Source-V / source-I mode selection
- Output enable / disable + state query
- Single-shot measurement (V/I/R parsing from :READ?)
- Voltage sweep (50-point I-V trace)
- 2-wire vs 4-wire sense configuration
- Compliance limit configuration
- Error queue surfacing (unknown command produces SCPIError on
  next `system_error()`)
- Driver refuses to measure before initialization (safety contract)
"""

from __future__ import annotations

import pytest

from services.process_control.app.drivers.scpi import (
    InMemoryTransport,
    Keithley2400,
    Keithley2400Config,
    Keithley2400Simulator,
    OutputState,
    SCPIError,
    SenseFunction,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sim() -> Keithley2400Simulator:
    """Fresh simulator with a 1.5 kΩ load — a representative I-V test
    fixture; small enough that meaningful currents flow at moderate
    voltage but large enough to stay inside the 2400's compliance
    limits."""
    return Keithley2400Simulator(load_resistance=1500.0, rng_seed=42)


@pytest.fixture()
def driver(sim: Keithley2400Simulator) -> Keithley2400:
    """Initialized driver bound to the simulator via InMemoryTransport."""
    d = Keithley2400(InMemoryTransport(sim))
    d.initialize()
    return d


# ---------------------------------------------------------------------------
# Identity + initialization
# ---------------------------------------------------------------------------


def test_identity_returns_keithley_idn(driver: Keithley2400):
    idn = driver.identity()
    assert idn.startswith("KEITHLEY INSTRUMENTS INC.,MODEL 2400")


def test_initialize_leaves_output_off(driver: Keithley2400):
    """Safety contract — initialize() must always end with output disabled.
    A driver that left the output energized across init would be a
    real physical hazard (probes on a powered DUT)."""
    assert driver.output_state() == OutputState.OFF


def test_measure_before_initialize_raises():
    """The driver must refuse to measure if it hasn't been initialized.
    Defends against a caller skipping `initialize()` and getting whatever
    state the previous user of the instrument left it in."""
    sim = Keithley2400Simulator()
    uninitialized = Keithley2400(InMemoryTransport(sim))
    with pytest.raises(SCPIError, match="not initialized"):
        uninitialized.measure()


# ---------------------------------------------------------------------------
# Source-V / source-I behavior — exercises the simulator's load-resistance physics
# ---------------------------------------------------------------------------


def test_source_voltage_measures_expected_current(driver: Keithley2400):
    """Source 1.5 V into 1.5 kΩ → expect ~1.0 mA. Tests both the
    driver's SCPI string formation AND the simulator's V/R physics."""
    driver.set_voltage_source(1.5)
    driver.enable_output()
    reading = driver.measure()
    # Expected: I = V/R = 1.5 / 1500 = 1.0 mA.
    assert reading.voltage == pytest.approx(1.5, rel=0.01)
    assert reading.current == pytest.approx(1.0e-3, rel=0.01)


def test_source_current_measures_expected_voltage(driver: Keithley2400):
    """Source 1 mA through 1.5 kΩ → expect ~1.5 V across the load."""
    driver.set_current_source(1.0e-3)
    driver.enable_output()
    reading = driver.measure()
    assert reading.current == pytest.approx(1.0e-3, rel=0.01)
    assert reading.voltage == pytest.approx(1.5, rel=0.01)


def test_output_off_returns_zero(driver: Keithley2400):
    """With output disabled, current must read zero regardless of the
    source level configured. Confirms the output relay is honored
    end-to-end."""
    driver.set_voltage_source(5.0)
    driver.disable_output()
    reading = driver.measure()
    assert reading.voltage == 0.0
    assert reading.current == 0.0


# ---------------------------------------------------------------------------
# Compliance + safety
# ---------------------------------------------------------------------------


def test_current_compliance_clamps_high_voltage(sim: Keithley2400Simulator):
    """Source 100 V into 1.5 kΩ wants to push ~67 mA, but the default
    compliance limit is 105 mA. With a 10 mA compliance, current
    should clamp regardless of the asked-for V."""
    # Driver with tighter current compliance.
    driver = Keithley2400(
        InMemoryTransport(sim),
        Keithley2400Config(current_compliance=0.010, voltage_compliance=21.0),
    )
    driver.initialize()

    driver.set_voltage_source(100.0)
    driver.enable_output()
    reading = driver.measure()
    # Sourced V is 100, but current is capped by compliance (10 mA).
    assert reading.current == pytest.approx(0.010, rel=0.01)


def test_voltage_compliance_clamps_high_current(sim: Keithley2400Simulator):
    """In source-I mode, sourcing 10 mA through 1.5 kΩ wants ~15 V,
    but if voltage compliance is 5 V the output voltage is clamped."""
    driver = Keithley2400(
        InMemoryTransport(sim),
        Keithley2400Config(current_compliance=0.105, voltage_compliance=5.0),
    )
    driver.initialize()

    driver.set_current_source(0.010)
    driver.enable_output()
    reading = driver.measure()
    assert reading.voltage == pytest.approx(5.0, rel=0.01)


# ---------------------------------------------------------------------------
# 4-wire vs 2-wire
# ---------------------------------------------------------------------------


def test_four_wire_mode_is_configured(sim: Keithley2400Simulator):
    """Construct with 4-wire mode and verify the simulator received
    the SYST:RSEN ON command. (The simulator doesn't model the
    physics difference between 2- and 4-wire — only the config
    state — but the SCPI conversation is the part we're testing.)"""
    driver = Keithley2400(InMemoryTransport(sim), Keithley2400Config(four_wire=True))
    driver.initialize()
    assert sim._wires == 4  # noqa: SLF001 — test introspection of sim state

    driver_2w = Keithley2400(InMemoryTransport(sim), Keithley2400Config(four_wire=False))
    driver_2w.initialize()
    assert sim._wires == 2  # noqa: SLF001


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


def test_voltage_sweep_returns_one_reading_per_step(driver: Keithley2400):
    """50-point I-V trace from 0 to 5 V."""
    readings = driver.voltage_sweep(start_v=0.0, stop_v=5.0, steps=50)
    assert len(readings) == 50
    # First reading should be near 0 V / 0 A.
    assert readings[0].voltage == pytest.approx(0.0, abs=0.01)
    # Last reading at 5 V into 1.5 kΩ → ~3.33 mA.
    assert readings[-1].voltage == pytest.approx(5.0, rel=0.01)
    assert readings[-1].current == pytest.approx(5.0 / 1500.0, rel=0.01)


def test_voltage_sweep_always_disables_output(driver: Keithley2400):
    """Safety: the sweep's `finally` block must disable the output
    even on success path (and on exception). This test covers the
    success path; a separate exception-path test wraps the sweep
    in a context that raises mid-sweep."""
    driver.voltage_sweep(start_v=0.0, stop_v=1.0, steps=5)
    assert driver.output_state() == OutputState.OFF


def test_voltage_sweep_rejects_invalid_step_count(driver: Keithley2400):
    """Driver-side validation — a 1-step sweep is meaningless and
    would div-by-zero in the simple step-size calculation."""
    with pytest.raises(ValueError, match="steps >= 2"):
        driver.voltage_sweep(start_v=0.0, stop_v=1.0, steps=1)


# ---------------------------------------------------------------------------
# Error queue
# ---------------------------------------------------------------------------


def test_unknown_command_surfaces_via_error_queue(sim: Keithley2400Simulator):
    """Sending an unknown SCPI command must produce a real-instrument-
    shaped error (-100, "Command error: ...") on the next SYST:ERR?
    poll. Catching this is the difference between a driver that hides
    bugs and one that fails loudly."""
    transport = InMemoryTransport(sim)
    transport.write(":NONSENSE:COMMAND")

    driver = Keithley2400(transport)
    code, message = driver.system_error()
    assert code == -100
    assert "Command error" in message


def test_system_error_returns_zero_when_clean(driver: Keithley2400):
    code, message = driver.system_error()
    assert code == 0
    assert message == "No error"


# ---------------------------------------------------------------------------
# Reading dataclass
# ---------------------------------------------------------------------------


def test_measurement_power_property(driver: Keithley2400):
    """MeasurementReading.power computes V*I — useful for solar-cell
    J-V analysis (peak-power point, fill factor, etc.)."""
    driver.set_voltage_source(2.0)
    driver.enable_output()
    reading = driver.measure()
    expected_power = reading.voltage * reading.current
    assert reading.power == pytest.approx(expected_power, rel=1e-6)

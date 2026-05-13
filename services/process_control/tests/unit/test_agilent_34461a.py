"""Tests for the Agilent 34461A DMM driver.

The DMM has a different abstraction from the Keithley SourceMeter
family: it measures only, no sourcing. Different SCPI verbs
(`:CONF:VOLT:DC`, `:READ?`, `:MEAS:VOLT:DC?`). These tests verify:

  - The architecture extends cross-vendor: same `SCPITransport`,
    `InMemoryTransport`, `InstrumentRegistry` plumbing as the
    Keithley family; new driver class slots in cleanly.
  - All six measurement functions (V_dc, V_ac, I_dc, I_ac, R, freq)
    produce a sensible reading via the simulator.
  - configure / read split works (set up once, fast repeated reads).
  - Driver refuses to measure before initialize() — same safety
    contract as the Keithley driver.
  - InstrumentRegistry routes `kind=agilent_34461a` to the DMM
    driver, not the Keithley path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.drivers.scpi import (  # noqa: E402
    Agilent34461A,
    Agilent34461AConfig,
    Agilent34461ASimulator,
    InMemoryTransport,
    MeasureFunction,
    SCPIError,
)
from app.instrument_registry import InstrumentRegistry, InstrumentSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sim() -> Agilent34461ASimulator:
    """Fresh simulator with default test values: 1.234 V offset,
    5 mA offset, 1.5 kΩ resistance."""
    return Agilent34461ASimulator(rng_seed=42)


@pytest.fixture()
def driver(sim: Agilent34461ASimulator) -> Agilent34461A:
    d = Agilent34461A(InMemoryTransport(sim))
    d.initialize()
    return d


# ---------------------------------------------------------------------------
# Identity + initialization
# ---------------------------------------------------------------------------


def test_identity_contains_agilent_and_34461a(driver: Agilent34461A):
    """*IDN? must surface the vendor + model. Pre-2014 firmware says
    'Agilent Technologies'; post-2014 says 'Keysight'. Both have
    '34461A' — that's the stable token to check on."""
    idn = driver.identity()
    assert "34461A" in idn
    assert idn.startswith("Agilent") or idn.startswith("Keysight")


def test_measure_before_initialize_raises():
    """Same safety contract as the Keithley driver — refuse to operate
    against unknown instrument state."""
    sim = Agilent34461ASimulator()
    uninitialized = Agilent34461A(InMemoryTransport(sim))
    with pytest.raises(SCPIError, match="not initialized"):
        uninitialized.measure_voltage_dc()


# ---------------------------------------------------------------------------
# Measurement functions — happy paths
# ---------------------------------------------------------------------------


def test_measure_voltage_dc_returns_simulated_offset(driver: Agilent34461A):
    """Default simulator returns ~1.234 V on VOLT:DC. The driver
    should pass that through unchanged (small noise on top)."""
    v = driver.measure_voltage_dc()
    assert v == pytest.approx(1.234, rel=0.01)


def test_measure_voltage_ac_returns_half_offset(driver: Agilent34461A):
    """Simulator returns half the DC value on AC — distinct so the
    driver can verify it's selecting the right function."""
    v_ac = driver.measure_voltage_ac()
    assert v_ac == pytest.approx(1.234 / 2, rel=0.01)


def test_measure_current_dc_returns_simulated_current(driver: Agilent34461A):
    """Default simulator returns 5 mA on CURR:DC."""
    i = driver.measure_current_dc()
    assert i == pytest.approx(0.005, rel=0.01)


def test_measure_resistance_returns_load(driver: Agilent34461A):
    """Default simulator has a 1.5 kΩ load — RES query should return
    that to within the simulator's noise floor."""
    r = driver.measure_resistance()
    assert r == pytest.approx(1500.0, rel=0.01)


def test_measure_resistance_4w_returns_same_default_value(driver: Agilent34461A):
    """The simulator doesn't model the 2-wire vs 4-wire difference
    (lead resistance) — both return the load value. The point of
    the test is to exercise the FRES SCPI command, not the physics."""
    r4 = driver.measure_resistance_4w()
    assert r4 == pytest.approx(1500.0, rel=0.01)


def test_measure_frequency_returns_line_frequency(driver: Agilent34461A):
    """Default simulator returns ~60 Hz (US line frequency)."""
    f = driver.measure_frequency()
    assert f == pytest.approx(60.0, rel=0.01)


def test_measure_with_explicit_range(driver: Agilent34461A):
    """`measure_voltage_dc(range_v=10)` should pass the explicit
    range through to the SCPI command — sim doesn't enforce it but
    the call shouldn't crash."""
    v = driver.measure_voltage_dc(range_v=10.0)
    assert v == pytest.approx(1.234, rel=0.01)


# ---------------------------------------------------------------------------
# configure / read split — fast repeated reads
# ---------------------------------------------------------------------------


def test_configure_then_read(driver: Agilent34461A):
    """Configure for resistance once, then repeatedly read. Faster
    than calling `:MEAS:RES?` each time (the real driver doesn't
    reconfigure on every read)."""
    driver.configure(MeasureFunction.RESISTANCE)
    r1 = driver.read()
    r2 = driver.read()
    r3 = driver.read()
    for r in (r1, r2, r3):
        assert r == pytest.approx(1500.0, rel=0.01)


def test_read_returns_correct_function_after_configure(driver: Agilent34461A):
    """After CONF for current, read() returns a current value, not a
    voltage — confirms the simulator state-tracks the configured
    function across read()s."""
    driver.configure(MeasureFunction.CURRENT_DC)
    assert driver.read() == pytest.approx(0.005, rel=0.01)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_unknown_command_surfaces_via_error_queue(sim: Agilent34461ASimulator):
    """Sending garbage to the DMM must produce -100 / 'Undefined header'
    in the error queue (matches real 34461A behavior)."""
    transport = InMemoryTransport(sim)
    transport.write(":NONSENSE:COMMAND")

    driver = Agilent34461A(transport)
    code, message = driver.system_error()
    assert code == -100
    assert "Undefined header" in message


def test_system_error_returns_zero_on_clean_queue(driver: Agilent34461A):
    code, message = driver.system_error()
    assert code == 0
    assert message == "No error"


# ---------------------------------------------------------------------------
# InstrumentRegistry routing
# ---------------------------------------------------------------------------


def test_registry_routes_agilent_to_dmm_driver():
    """An InstrumentSpec with kind=agilent_34461a must produce an
    Agilent34461A driver, not a Keithley2400."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="dmm-1",
                kind="agilent_34461a",
                visa_address=None,
            )
        ]
    )
    driver, transport = registry.connect("dmm-1")
    try:
        assert isinstance(driver, Agilent34461A)
        assert "34461A" in driver.identity()
    finally:
        transport.close()


def test_registry_supports_mixed_kinds():
    """One registry can hold both an SMU and a DMM simultaneously,
    each routed to the right driver class. Validates the dispatch-
    by-kind architecture without requiring two separate registries."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="smu-1",
                kind="keithley_2400",
                visa_address=None,
            ),
            InstrumentSpec(
                instrument_id="dmm-1",
                kind="agilent_34461a",
                visa_address=None,
            ),
        ]
    )
    smu_driver, smu_t = registry.connect("smu-1")
    try:
        assert "MODEL 2400" in smu_driver.identity()
    finally:
        smu_t.close()

    dmm_driver, dmm_t = registry.connect("dmm-1")
    try:
        assert "34461A" in dmm_driver.identity()
    finally:
        dmm_t.close()


def test_registry_rejects_truly_unknown_kind():
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="x",
                kind="tektronix_2000",  # not registered
                visa_address=None,
            )
        ]
    )
    with pytest.raises(ValueError, match="unsupported kind"):
        registry.connect("x")

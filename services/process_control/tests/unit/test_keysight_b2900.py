"""Tests for the Keysight B2900 SMU driver.

The B2900 is a cross-vendor SMU — same source-and-measure abstraction
as the Keithley 2400 family, but a different SCPI dialect:

  - No "MODEL" token in *IDN? — model is just the second comma field.
  - Source-function selection is `:SOUR:FUNC:MODE` (extra `:MODE`).
  - Remote sense is `:SENS:REM`, not `:SYST:RSEN`.
  - Multi-function sense: `:SENS:FUNC "VOLT","CURR"`.
  - `:MEAS?` returns whatever's in `:FORM:ELEM:SENS` (V,I by default).

These tests verify the family-parametric driver extends across this
second SMU vendor — same SCPITransport plumbing, same InstrumentRegistry,
distinct driver class, distinct dialect, and the platform code that
talks to drivers (sweeps, single-shot measures) works unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.drivers.scpi import (  # noqa: E402
    KEYSIGHT_B2900_MODELS,
    InMemoryTransport,
    KeysightB2900,
    KeysightB2900Config,
    KeysightB2900Simulator,
    KeysightB2901ASimulator,
    KeysightB2902ASimulator,
    KeysightB2911ASimulator,
    KeysightB2912ASimulator,
    KeysightB2961ASimulator,
    KeysightB2962ASimulator,
    SCPIError,
    SourceFunction,
    get_b2900_model_spec,
    parse_keysight_model_from_idn,
    validate_compliance_against_b2900,
    verify_b2900_idn_matches_kind,
)
from app.drivers.scpi.keysight_b2900_models import InstrumentModelMismatch  # noqa: E402
from app.instrument_registry import InstrumentRegistry, InstrumentSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Model registry contents
# ---------------------------------------------------------------------------


def test_b2900_registry_covers_full_family():
    """All six family members must be registered. Adding more is a
    one-line addition; this guards against existing entries being
    silently removed during refactors."""
    for kind in (
        "keysight_b2901a",
        "keysight_b2902a",
        "keysight_b2911a",
        "keysight_b2912a",
        "keysight_b2961a",
        "keysight_b2962a",
    ):
        assert kind in KEYSIGHT_B2900_MODELS


def test_b2901a_envelope():
    """The B2901A is 21V / 3A continuous — the family's base spec."""
    spec = get_b2900_model_spec("keysight_b2901a")
    assert spec.max_voltage == pytest.approx(21.0)
    assert spec.max_current == pytest.approx(3.0)
    assert spec.channels == 1


def test_b2961a_is_high_power():
    """The B2961A is the low-noise high-power variant — ≥200 V."""
    spec = get_b2900_model_spec("keysight_b2961a")
    assert spec.max_voltage >= 200.0


def test_2_channel_variants_report_2_channels():
    """B2902A / B2912A / B2962A are the dual-channel variants."""
    for kind in ("keysight_b2902a", "keysight_b2912a", "keysight_b2962a"):
        assert get_b2900_model_spec(kind).channels == 2


def test_get_b2900_model_spec_raises_on_unknown_kind():
    with pytest.raises(KeyError, match="Unknown Keysight B2900 kind"):
        get_b2900_model_spec("keysight_b9999")


# ---------------------------------------------------------------------------
# IDN strings — each family member returns its own model token
# ---------------------------------------------------------------------------


def test_b2901a_simulator_idn():
    sim = KeysightB2901ASimulator()
    assert "B2901A" in sim.IDN_STRING
    assert "Keysight" in sim.IDN_STRING


def test_b2902a_simulator_idn_distinct_from_b2901a():
    """The substring check matters for auto-detection — B2902A must NOT
    contain 'B2901' (which would be a false positive)."""
    sim = KeysightB2902ASimulator()
    assert "B2902A" in sim.IDN_STRING
    assert "B2901" not in sim.IDN_STRING


def test_b2911a_b2912a_b2961a_b2962a_idns():
    """Sanity-check the remaining four advertise their own model."""
    for sim_cls, expected in (
        (KeysightB2911ASimulator, "B2911A"),
        (KeysightB2912ASimulator, "B2912A"),
        (KeysightB2961ASimulator, "B2961A"),
        (KeysightB2962ASimulator, "B2962A"),
    ):
        assert expected in sim_cls().IDN_STRING


# ---------------------------------------------------------------------------
# IDN parser
# ---------------------------------------------------------------------------


def test_parse_keysight_idn_returns_second_field():
    """Real-world IDN shape: vendor, model, serial, firmware."""
    idn = "Keysight Technologies,B2901A,MY12345678,1.2.3-1.0.0-2.0"
    assert parse_keysight_model_from_idn(idn) == "B2901A"


def test_parse_keysight_idn_handles_agilent_branding():
    """Pre-2014 firmware reports 'Agilent Technologies' on the same
    hardware. The model field is still the model — parser ignores vendor."""
    idn = "Agilent Technologies,B2902A,MY00000001,1.0.0"
    assert parse_keysight_model_from_idn(idn) == "B2902A"


def test_parse_keysight_idn_returns_none_on_malformed():
    """No commas → can't be a SCPI IDN. Return None, don't crash."""
    assert parse_keysight_model_from_idn("garbage") is None
    assert parse_keysight_model_from_idn("") is None


def test_verify_b2900_idn_raises_on_mismatch():
    """Configured kind B2901A but the wire returned B2902A — that's a
    cabling / config mistake, must raise."""
    with pytest.raises(InstrumentModelMismatch, match="expects model B2901A"):
        verify_b2900_idn_matches_kind(
            "keysight_b2901a",
            "Keysight Technologies,B2902A,MY00000001,1.0.0",
        )


def test_verify_b2900_idn_permissive_on_unparseable():
    """Clone instrument or mangled response — caller chooses to log,
    not raise. The verifier must not raise on unparseable input."""
    verify_b2900_idn_matches_kind("keysight_b2901a", "garbage-not-an-idn")


# ---------------------------------------------------------------------------
# Compliance validation
# ---------------------------------------------------------------------------


def test_compliance_within_b2901a_envelope_passes():
    """21 V / 3 A is the B2901A's nominal continuous envelope. At the
    limit, must not raise."""
    validate_compliance_against_b2900(
        "keysight_b2901a", voltage_compliance=21.0, current_compliance=3.0
    )


def test_compliance_rejects_overvoltage_on_b2901a():
    """300 V on a B2901A must raise — way past the 21 V continuous limit."""
    with pytest.raises(ValueError, match="exceeds B2901A limit"):
        validate_compliance_against_b2900(
            "keysight_b2901a", voltage_compliance=300.0, current_compliance=1.0
        )


def test_compliance_allows_high_voltage_on_b2961a():
    """200 V is over the B2901A's 21 V cap but well within the B2961A's
    200 V envelope. Same compliance value must pass for the B2961A."""
    validate_compliance_against_b2900(
        "keysight_b2961a", voltage_compliance=200.0, current_compliance=1.0
    )


def test_compliance_rejects_overcurrent():
    with pytest.raises(ValueError, match="exceeds B2901A limit"):
        validate_compliance_against_b2900(
            "keysight_b2901a", voltage_compliance=10.0, current_compliance=10.0
        )


# ---------------------------------------------------------------------------
# Driver lifecycle + identity
# ---------------------------------------------------------------------------


def test_driver_initialize_then_identity():
    sim = KeysightB2900Simulator()
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    idn = driver.identity()
    assert "Keysight" in idn
    assert "B2901A" in idn


def test_driver_measure_before_initialize_raises():
    """Same safety contract as the Keithley driver — refuse to operate
    against unknown instrument state."""
    sim = KeysightB2900Simulator()
    uninit = KeysightB2900(InMemoryTransport(sim))
    with pytest.raises(SCPIError, match="not initialized"):
        uninit.measure()


def test_driver_initialize_is_idempotent():
    """Re-init should re-apply config without corrupting state."""
    sim = KeysightB2900Simulator()
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    driver.initialize()
    # Output is forced OFF by initialize() as a safety default.
    assert driver.output_state() is False


# ---------------------------------------------------------------------------
# Source + measurement
# ---------------------------------------------------------------------------


def test_set_voltage_source_uses_mode_token(monkeypatch):
    """The B2900 dialect requires `:SOUR:FUNC:MODE VOLT`, NOT the
    Keithley's `:SOUR:FUNC VOLT`. Verify the driver emits the MODE
    token by capturing the wire-level writes."""
    sim = KeysightB2900Simulator()
    transport = InMemoryTransport(sim)
    driver = KeysightB2900(transport)
    driver.initialize()

    seen_commands = []
    original_write = transport.write

    def capture_write(cmd: str) -> None:
        seen_commands.append(cmd)
        original_write(cmd)

    monkeypatch.setattr(transport, "write", capture_write)
    driver.set_voltage_source(1.0)

    # MODE token must appear; the bare ":SOUR:FUNC VOLT" must not.
    assert any(":SOUR:FUNC:MODE VOLT" in c for c in seen_commands)
    assert not any(c.strip() == ":SOUR:FUNC VOLT" for c in seen_commands)


def test_full_source_measure_round_trip():
    """Source 1V across 1.5 kΩ, expect ~0.667 mA. This is the same
    physics test the Keithley driver passes — confirms the simulator
    physics + driver are compatible across the architectural seam."""
    sim = KeysightB2900Simulator(load_resistance=1500.0)
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    driver.set_voltage_source(1.0)
    driver.enable_output()

    reading = driver.measure()
    assert reading.voltage == pytest.approx(1.0, rel=0.01)
    # I = V/R = 1/1500 = 666.67 µA
    assert reading.current == pytest.approx(1.0 / 1500.0, rel=0.01)
    driver.disable_output()


def test_current_source_mode():
    """Source 1 mA into 1.5 kΩ — expect V = 1.5 V. Tests CURR mode
    routes through `:SOUR:FUNC:MODE CURR` correctly."""
    sim = KeysightB2900Simulator(load_resistance=1500.0)
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    driver.set_current_source(0.001)
    driver.enable_output()

    reading = driver.measure()
    # V = I * R = 0.001 * 1500 = 1.5
    assert reading.voltage == pytest.approx(1.5, rel=0.01)
    driver.disable_output()


def test_output_state_round_trip():
    sim = KeysightB2900Simulator()
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    assert driver.output_state() is False
    driver.enable_output()
    assert driver.output_state() is True
    driver.disable_output()
    assert driver.output_state() is False


def test_set_source_function_enum():
    """The driver should accept SourceFunction enum values for setting
    the source mode without specifying a level."""
    sim = KeysightB2900Simulator()
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    driver.set_source_function(SourceFunction.CURRENT)
    # Verify by querying the simulator's mode through the source query.
    # (Probing internal state is acceptable — this is a unit test for
    # the driver-to-simulator interaction.)
    assert sim._source_mode == "CURR"


# ---------------------------------------------------------------------------
# Voltage sweep
# ---------------------------------------------------------------------------


def test_voltage_sweep_returns_one_reading_per_step():
    sim = KeysightB2900Simulator(load_resistance=1000.0)
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()

    readings = driver.voltage_sweep(start_v=0.0, stop_v=5.0, steps=11)
    assert len(readings) == 11
    # Last point: 5 V across 1 kΩ → 5 mA, but compliance defaults to 0.1 A.
    assert readings[-1].voltage == pytest.approx(5.0, rel=0.01)
    assert readings[-1].current == pytest.approx(5.0 / 1000.0, rel=0.01)


def test_voltage_sweep_disables_output_on_exit():
    """Safety contract: sweep MUST de-energize the output before
    returning, even on the happy path. (Exceptional paths are covered
    by the finally: in the driver.)"""
    sim = KeysightB2900Simulator()
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    driver.voltage_sweep(start_v=0.0, stop_v=1.0, steps=2)
    assert driver.output_state() is False


def test_voltage_sweep_rejects_too_few_steps():
    sim = KeysightB2900Simulator()
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    with pytest.raises(ValueError, match="steps >= 2"):
        driver.voltage_sweep(start_v=0.0, stop_v=1.0, steps=1)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_system_error_clean_queue():
    sim = KeysightB2900Simulator()
    driver = KeysightB2900(InMemoryTransport(sim))
    driver.initialize()
    code, message = driver.system_error()
    assert code == 0
    assert message == "No error"


def test_unknown_command_queues_error():
    """Sending garbage must enqueue -100 / Command error, matching real
    B2900 behavior."""
    sim = KeysightB2900Simulator()
    transport = InMemoryTransport(sim)
    transport.write(":NONSENSE")

    driver = KeysightB2900(transport)
    code, message = driver.system_error()
    assert code == -100
    assert "Command error" in message


# ---------------------------------------------------------------------------
# InstrumentRegistry routing
# ---------------------------------------------------------------------------


def test_registry_routes_b2901a_to_b2900_driver():
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="smu-1",
                kind="keysight_b2901a",
                visa_address=None,
                voltage_compliance=10.0,
                current_compliance=0.5,
            )
        ]
    )
    driver, transport = registry.connect("smu-1")
    try:
        assert isinstance(driver, KeysightB2900)
        assert "B2901A" in driver.identity()
    finally:
        transport.close()


def test_registry_routes_b2961a_to_b2900_driver_with_high_voltage():
    """The B2961A allows 200 V compliance; the B2901A would reject it.
    Verify the registry routes by kind and uses the right model spec."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="hv-smu",
                kind="keysight_b2961a",
                visa_address=None,
                voltage_compliance=150.0,
                current_compliance=1.0,
            )
        ]
    )
    driver, transport = registry.connect("hv-smu")
    try:
        assert "B2961A" in driver.identity()
    finally:
        transport.close()


def test_registry_rejects_over_envelope_b2900_at_connect():
    """A B2901A with voltage_compliance=300 must raise at connect()."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="bad",
                kind="keysight_b2901a",
                visa_address=None,
                voltage_compliance=300.0,
                current_compliance=1.0,
            )
        ]
    )
    with pytest.raises(ValueError, match="exceeds B2901A limit"):
        registry.connect("bad")


def test_registry_supports_all_three_vendor_families():
    """One registry holds Keithley + Keysight + Agilent simultaneously.
    The full cross-vendor proof: register-by-kind dispatch works
    uniformly regardless of vendor or driver class."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="k2400",
                kind="keithley_2400",
                visa_address=None,
            ),
            InstrumentSpec(
                instrument_id="b2901a",
                kind="keysight_b2901a",
                visa_address=None,
            ),
            InstrumentSpec(
                instrument_id="dmm",
                kind="agilent_34461a",
                visa_address=None,
            ),
        ]
    )
    # Each driver opens, reports its identity, closes cleanly.
    for instrument_id, expected_token in (
        ("k2400", "MODEL 2400"),
        ("b2901a", "B2901A"),
        ("dmm", "34461A"),
    ):
        driver, transport = registry.connect(instrument_id)
        try:
            assert (
                expected_token in driver.identity()
            ), f"{instrument_id} identity should contain {expected_token!r}"
        finally:
            transport.close()

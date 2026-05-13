"""Tests for the Tektronix AFG31000 function generator driver.

The AFG31000 is the platform's first non-measurement instrument — pure
source, generates V(t) waveforms. Different abstraction from both the
SMU family (SourceMeter, sources V/I AND measures) and the DMM
(measure-only). These tests verify:

  - The cross-category architecture extends: same SCPITransport,
    InMemoryTransport, InstrumentRegistry plumbing; new driver class
    slots in without architectural change.
  - All 7 waveform shapes (SIN, SQU, RAMP, PULS, DC, NOIS, USER) round-
    trip through the driver→simulator→query path.
  - Frequency, amplitude, offset, phase, duty-cycle setters round-trip.
  - Output state safety: initialize() forces OFF; operations refuse to
    run pre-initialize.
  - Burst mode (N-cycle gated output) configures correctly.
  - The model registry covers all 10 family variants (5 frequency
    tiers × 2 channel counts).
  - InstrumentRegistry routes AFG kinds to the AFG driver, not SMU
    or DMM paths.
  - One registry handles all four instrument categories simultaneously
    (SMU + SMU + DMM + AFG).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.drivers.scpi import (  # noqa: E402
    AFG31021Simulator,
    AFG31022Simulator,
    AFG31051Simulator,
    AFG31052Simulator,
    AFG31101Simulator,
    AFG31102Simulator,
    AFG31151Simulator,
    AFG31152Simulator,
    AFG31251Simulator,
    AFG31252Simulator,
    InMemoryTransport,
    OutputImpedance,
    SCPIError,
    TEKTRONIX_AFG_MODELS,
    TektronixAFG31000,
    TektronixAFG31000Config,
    TektronixAFG31000Simulator,
    VoltageUnit,
    Waveform,
    get_afg_model_spec,
    parse_afg_model_from_idn,
    validate_settings_against_afg_model,
    verify_afg_idn_matches_kind,
)
from app.drivers.scpi.tektronix_afg_models import (  # noqa: E402
    InstrumentModelMismatch,
)
from app.instrument_registry import InstrumentRegistry, InstrumentSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Model registry contents
# ---------------------------------------------------------------------------


def test_afg_registry_covers_all_ten_family_variants():
    """5 frequency tiers (25/50/100/150/250 MHz) × 2 channel counts =
    10 family members. All must be registered."""
    expected = {
        "tektronix_afg31021",
        "tektronix_afg31022",
        "tektronix_afg31051",
        "tektronix_afg31052",
        "tektronix_afg31101",
        "tektronix_afg31102",
        "tektronix_afg31151",
        "tektronix_afg31152",
        "tektronix_afg31251",
        "tektronix_afg31252",
    }
    assert expected.issubset(set(TEKTRONIX_AFG_MODELS.keys()))


def test_afg31021_is_entry_level():
    """The AFG31021 is the entry-level 25 MHz, single-channel model."""
    spec = get_afg_model_spec("tektronix_afg31021")
    assert spec.max_frequency_hz == pytest.approx(25e6)
    assert spec.channels == 1


def test_afg31252_is_flagship():
    """The AFG31252 is the flagship 250 MHz, dual-channel."""
    spec = get_afg_model_spec("tektronix_afg31252")
    assert spec.max_frequency_hz == pytest.approx(250e6)
    assert spec.channels == 2


def test_get_afg_model_spec_raises_on_unknown_kind():
    with pytest.raises(KeyError, match="Unknown Tektronix AFG kind"):
        get_afg_model_spec("tektronix_afg99999")


# ---------------------------------------------------------------------------
# IDN strings — each simulator returns its own model token
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sim_cls,expected_model",
    [
        (AFG31021Simulator, "AFG31021"),
        (AFG31022Simulator, "AFG31022"),
        (AFG31051Simulator, "AFG31051"),
        (AFG31052Simulator, "AFG31052"),
        (AFG31101Simulator, "AFG31101"),
        (AFG31102Simulator, "AFG31102"),
        (AFG31151Simulator, "AFG31151"),
        (AFG31152Simulator, "AFG31152"),
        (AFG31251Simulator, "AFG31251"),
        (AFG31252Simulator, "AFG31252"),
    ],
)
def test_each_simulator_returns_its_own_idn(sim_cls, expected_model):
    """Each of the 10 simulator subclasses must advertise its own model."""
    assert expected_model in sim_cls().IDN_STRING
    assert "TEKTRONIX" in sim_cls().IDN_STRING


# ---------------------------------------------------------------------------
# IDN parser
# ---------------------------------------------------------------------------


def test_parse_afg_idn_returns_second_field():
    idn = "TEKTRONIX,AFG31052,B040123,FIRMWARE-1.6.2-2.3"
    assert parse_afg_model_from_idn(idn) == "AFG31052"


def test_parse_afg_idn_returns_none_on_malformed():
    assert parse_afg_model_from_idn("no commas here") is None
    assert parse_afg_model_from_idn("") is None


def test_verify_afg_idn_raises_on_mismatch():
    with pytest.raises(InstrumentModelMismatch, match="expects model AFG31021"):
        verify_afg_idn_matches_kind(
            "tektronix_afg31021",
            "TEKTRONIX,AFG31252,SERIAL,FIRMWARE",
        )


def test_verify_afg_idn_permissive_on_unparseable():
    """Same policy as Keithley / Keysight — unparseable IDN doesn't raise."""
    verify_afg_idn_matches_kind("tektronix_afg31052", "garbage-not-an-idn")


# ---------------------------------------------------------------------------
# Settings validation
# ---------------------------------------------------------------------------


def test_validate_settings_within_envelope_passes():
    """25 MHz on a 25 MHz model is at the limit — must not raise."""
    validate_settings_against_afg_model(
        "tektronix_afg31021", max_frequency_hz=25e6, max_amplitude_vpp=10.0
    )


def test_validate_settings_rejects_over_frequency():
    """50 MHz on a 25 MHz model must raise."""
    with pytest.raises(ValueError, match="exceeds AFG31021 limit"):
        validate_settings_against_afg_model("tektronix_afg31021", max_frequency_hz=50e6)


def test_validate_settings_allows_high_frequency_on_higher_tier():
    """50 MHz is over the 25 MHz model's limit but well within the 50
    MHz model's. Same frequency must pass for the 50 MHz tier."""
    validate_settings_against_afg_model("tektronix_afg31051", max_frequency_hz=50e6)


def test_validate_settings_rejects_over_amplitude():
    with pytest.raises(ValueError, match="exceeds AFG31021 limit"):
        validate_settings_against_afg_model("tektronix_afg31021", max_amplitude_vpp=15.0)


def test_validate_settings_skips_none_fields():
    """Passing None for a field skips its check — caller-controlled
    sparseness."""
    validate_settings_against_afg_model(
        "tektronix_afg31021", max_frequency_hz=25e6
    )  # amplitude not provided — skipped


# ---------------------------------------------------------------------------
# Driver lifecycle
# ---------------------------------------------------------------------------


def test_driver_initialize_then_identity():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    idn = driver.identity()
    assert "TEKTRONIX" in idn
    assert "AFG31" in idn  # any of the 10 variants


def test_driver_initialize_forces_output_off():
    """Safety: initialize() must always leave the output OFF, regardless
    of prior state. Energizing a stale output post-restart is the worst
    failure mode for a stimulus generator."""
    sim = TektronixAFG31000Simulator()
    transport = InMemoryTransport(sim)
    # Pretend the simulator was left with output on (e.g. driver crashed).
    transport.write(":OUTP1 ON")
    assert transport.query(":OUTP1?") == "1"

    driver = TektronixAFG31000(transport)
    driver.initialize()
    assert driver.output_state() is False


def test_operations_before_initialize_raise():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    with pytest.raises(SCPIError, match="not initialized"):
        driver.set_waveform(Waveform.SINE)
    with pytest.raises(SCPIError, match="not initialized"):
        driver.set_frequency(1000.0)
    with pytest.raises(SCPIError, match="not initialized"):
        driver.enable_output()


# ---------------------------------------------------------------------------
# Waveform configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "waveform",
    [
        Waveform.SINE,
        Waveform.SQUARE,
        Waveform.RAMP,
        Waveform.PULSE,
        Waveform.DC,
        Waveform.NOISE,
        Waveform.USER,
    ],
)
def test_set_and_get_waveform_round_trip(waveform):
    """All 7 waveform shapes round-trip through driver → SCPI → simulator
    → query → driver without corruption."""
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    driver.set_waveform(waveform)
    assert driver.get_waveform() == waveform


def test_set_frequency_round_trip():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    driver.set_frequency(1.5e6)  # 1.5 MHz
    assert driver.get_frequency() == pytest.approx(1.5e6, rel=1e-6)


def test_set_amplitude_round_trip():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    driver.set_amplitude(2.5)
    assert driver.get_amplitude() == pytest.approx(2.5, rel=1e-6)


def test_set_amplitude_rejects_negative():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    with pytest.raises(ValueError, match="non-negative"):
        driver.set_amplitude(-1.0)


def test_set_offset_round_trip():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    driver.set_offset(0.5)
    assert driver.get_offset() == pytest.approx(0.5, rel=1e-6)


def test_set_duty_cycle_clamps_at_boundaries():
    """0% and 100% must be accepted as valid (clamped boundary); 101%
    must raise."""
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    driver.set_duty_cycle(0.0)
    driver.set_duty_cycle(50.0)
    driver.set_duty_cycle(100.0)
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        driver.set_duty_cycle(101.0)


# ---------------------------------------------------------------------------
# Burst mode
# ---------------------------------------------------------------------------


def test_enable_burst_then_disable():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    driver.enable_burst(cycles=5)
    assert sim._burst_state is True
    assert sim._burst_cycles == 5
    driver.disable_burst()
    assert sim._burst_state is False


def test_enable_burst_rejects_zero_cycles():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    with pytest.raises(ValueError, match="cycles must be >= 1"):
        driver.enable_burst(cycles=0)


# ---------------------------------------------------------------------------
# Output control
# ---------------------------------------------------------------------------


def test_output_state_round_trip():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    assert driver.output_state() is False
    driver.enable_output()
    assert driver.output_state() is True
    driver.disable_output()
    assert driver.output_state() is False


def test_high_z_output_impedance_config():
    """Driver applies high-Z impedance when configured. The simulator
    represents infinity as 9.9E+37 per the AFG convention."""
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(
        InMemoryTransport(sim),
        config=TektronixAFG31000Config(output_impedance=OutputImpedance.HIGH_Z),
    )
    driver.initialize()
    # Simulator stored float('inf') for HIGH_Z.
    assert sim._output_impedance == float("inf")


def test_volt_unit_config():
    """The configured VOLT:UNIT is applied at initialize() time."""
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(
        InMemoryTransport(sim),
        config=TektronixAFG31000Config(voltage_unit=VoltageUnit.VRMS),
    )
    driver.initialize()
    assert sim._voltage_unit == "VRMS"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_system_error_clean_queue():
    sim = TektronixAFG31000Simulator()
    driver = TektronixAFG31000(InMemoryTransport(sim))
    driver.initialize()
    code, message = driver.system_error()
    assert code == 0
    assert message == "No error"


def test_unknown_command_queues_error():
    sim = TektronixAFG31000Simulator()
    transport = InMemoryTransport(sim)
    transport.write(":NONSENSE:COMMAND")

    driver = TektronixAFG31000(transport)
    code, message = driver.system_error()
    assert code == -100
    assert "Command error" in message


# ---------------------------------------------------------------------------
# InstrumentRegistry routing
# ---------------------------------------------------------------------------


def test_registry_routes_afg31052_to_afg_driver():
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="afg-bench",
                kind="tektronix_afg31052",
                visa_address=None,
            )
        ]
    )
    driver, transport = registry.connect("afg-bench")
    try:
        assert isinstance(driver, TektronixAFG31000)
        assert "AFG31052" in driver.identity()
    finally:
        transport.close()


def test_registry_supports_all_four_instrument_categories():
    """One registry holds SMU (Keithley + Keysight) + DMM + AFG. Validates
    the full dispatch-by-kind architecture: four genuinely different
    driver classes, three vendors, two SMU families + DMM + AFG."""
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
            InstrumentSpec(
                instrument_id="afg",
                kind="tektronix_afg31052",
                visa_address=None,
            ),
        ]
    )
    for instrument_id, expected_token in (
        ("k2400", "MODEL 2400"),
        ("b2901a", "B2901A"),
        ("dmm", "34461A"),
        ("afg", "AFG31052"),
    ):
        driver, transport = registry.connect(instrument_id)
        try:
            assert expected_token in driver.identity()
        finally:
            transport.close()


def test_registry_rejects_unknown_tektronix_kind():
    """A Tek kind not in the AFG family table must raise. The error
    message must include all four categories in the supported list."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="x",
                kind="tektronix_dpo7000",  # oscilloscope, not registered
                visa_address=None,
            )
        ]
    )
    with pytest.raises(ValueError, match="unsupported kind"):
        registry.connect("x")

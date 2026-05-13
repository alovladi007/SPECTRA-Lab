"""Tests for the Keithley SMU model registry.

The 2410 / 2420 simulators are intentionally thin subclasses of
Keithley2400Simulator (same SCPI dialect, different IDN string).
These tests verify:

  - Each model's *IDN? returns the right MODEL nnnn token so an
    auto-detection step can sanity-check what's on the wire.
  - The model registry's compliance-validation surfaces an out-of-range
    configuration as a ValueError at config-load time (before any SCPI
    command flies — the real instrument would error -222 which is a
    less useful failure mode).
  - The InstrumentRegistry uses the right simulator subclass based on
    the `kind` env-var token.
  - The full driver-over-simulator end-to-end flow works for a 2410
    just as for a 2400 — confirms the family-parametric architecture
    actually extends as intended.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Match the sys.path-hack pattern the other process_control tests use.
_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.drivers.scpi import (  # noqa: E402
    KEITHLEY_SMU_MODELS,
    InMemoryTransport,
    Keithley2400,
    Keithley2400Config,
    Keithley2400Simulator,
    Keithley2410Simulator,
    Keithley2420Simulator,
    get_model_spec,
    validate_compliance_against_model,
)
from app.instrument_registry import InstrumentRegistry, InstrumentSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Model registry contents
# ---------------------------------------------------------------------------


def test_model_registry_covers_2400_2410_2420():
    """At least these three family members must be registered. Adding
    more (2401, 2425, ...) is a one-line addition to KEITHLEY_SMU_MODELS;
    this test guards against the existing three being removed."""
    assert "keithley_2400" in KEITHLEY_SMU_MODELS
    assert "keithley_2410" in KEITHLEY_SMU_MODELS
    assert "keithley_2420" in KEITHLEY_SMU_MODELS


def test_2410_has_high_voltage_range():
    """The 2410 is the high-voltage variant — must allow ≥1000 V
    of compliance."""
    spec = get_model_spec("keithley_2410")
    assert spec.max_voltage >= 1000.0
    assert spec.max_current <= 1.5


def test_2420_has_high_current_range():
    """The 2420 is the high-current variant — must allow ≥3 A
    but with reduced voltage."""
    spec = get_model_spec("keithley_2420")
    assert spec.max_current >= 3.0
    assert spec.max_voltage <= 100.0


def test_get_model_spec_raises_on_unknown_kind():
    with pytest.raises(KeyError, match="Unknown Keithley SMU kind"):
        get_model_spec("keithley_9999")


# ---------------------------------------------------------------------------
# IDN strings — each simulator returns its own model token
# ---------------------------------------------------------------------------


def test_2400_simulator_idn_contains_model_2400():
    sim = Keithley2400Simulator()
    assert "MODEL 2400" in sim.IDN_STRING


def test_2410_simulator_idn_contains_model_2410():
    sim = Keithley2410Simulator()
    assert "MODEL 2410" in sim.IDN_STRING
    # And specifically NOT "MODEL 2400" — the substring check matters
    # for the auto-detection story.
    assert "MODEL 2400" not in sim.IDN_STRING


def test_2420_simulator_idn_contains_model_2420():
    sim = Keithley2420Simulator()
    assert "MODEL 2420" in sim.IDN_STRING


# ---------------------------------------------------------------------------
# Compliance validation
# ---------------------------------------------------------------------------


def test_validate_compliance_within_range_passes():
    """200 V on a 2400 — at the limit, should not raise."""
    validate_compliance_against_model(
        "keithley_2400", voltage_compliance=200.0, current_compliance=1.0
    )


def test_validate_compliance_rejects_overvoltage_on_2400():
    """500 V on a 2400 must raise (max is 200 V). Surfacing this as
    a Python-level ValueError beats letting the instrument respond
    with SCPI error -222."""
    with pytest.raises(ValueError, match="exceeds 2400 limit"):
        validate_compliance_against_model(
            "keithley_2400", voltage_compliance=500.0, current_compliance=1.0
        )


def test_validate_compliance_allows_high_voltage_on_2410():
    """500 V is over the 2400's limit but well within the 2410's
    (1100 V). The same compliance value must pass for 2410."""
    validate_compliance_against_model(
        "keithley_2410", voltage_compliance=500.0, current_compliance=1.0
    )


def test_validate_compliance_rejects_overcurrent_on_2400():
    with pytest.raises(ValueError, match="exceeds 2400 limit"):
        validate_compliance_against_model(
            "keithley_2400", voltage_compliance=10.0, current_compliance=2.0
        )


def test_validate_compliance_allows_high_current_on_2420():
    """The 2420 has ≥3 A of current range — 2 A must pass."""
    validate_compliance_against_model(
        "keithley_2420", voltage_compliance=30.0, current_compliance=2.0
    )


# ---------------------------------------------------------------------------
# InstrumentRegistry routes the right simulator
# ---------------------------------------------------------------------------


def test_registry_connects_2410_with_2410_simulator():
    """An InstrumentSpec with kind=keithley_2410 must produce a driver
    whose underlying simulator returns the 2410 IDN string."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="hv-station",
                kind="keithley_2410",
                visa_address=None,
                voltage_compliance=500.0,
                current_compliance=0.5,
            )
        ]
    )
    driver, transport = registry.connect("hv-station")
    try:
        idn = driver.identity()
        assert "MODEL 2410" in idn
    finally:
        transport.close()


def test_registry_connects_2420_with_2420_simulator():
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="hc-station",
                kind="keithley_2420",
                visa_address=None,
                voltage_compliance=20.0,
                current_compliance=2.0,
            )
        ]
    )
    driver, transport = registry.connect("hc-station")
    try:
        idn = driver.identity()
        assert "MODEL 2420" in idn
    finally:
        transport.close()


def test_registry_rejects_over_range_compliance_at_connect():
    """The registry validates compliance against model limits at
    connect() time — before any SCPI commands run. A 2400 with
    voltage_compliance=500 must raise on connect()."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="bad-config",
                kind="keithley_2400",
                visa_address=None,
                voltage_compliance=500.0,  # exceeds 2400's 200 V max
                current_compliance=0.5,
            )
        ]
    )
    with pytest.raises(ValueError, match="exceeds 2400 limit"):
        registry.connect("bad-config")


def test_registry_rejects_unknown_kind():
    """A kind not in any registered family must raise. (agilent_34461a
    used to play this role here, but it's now a real supported kind —
    the Agilent DMM PR added it. Use a truly-fake kind instead.)"""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="x",
                kind="tektronix_dpo7000",  # no driver for this exists
                visa_address=None,
            )
        ]
    )
    with pytest.raises(ValueError, match="unsupported kind"):
        registry.connect("x")


# ---------------------------------------------------------------------------
# Driver end-to-end against the 2410 simulator
# ---------------------------------------------------------------------------


def test_2410_full_sweep_round_trip():
    """The same Keithley2400 driver class drives a 2410 simulator
    through a full initialize → source → measure → sweep round trip.
    Validates the family-parametric architecture: no driver-side
    change required to support a new family member."""
    sim = Keithley2410Simulator(load_resistance=1500.0)
    transport = InMemoryTransport(sim)
    driver = Keithley2400(
        transport,
        config=Keithley2400Config(
            voltage_compliance=500.0,  # well within 2410's 1100 V max
            current_compliance=0.5,
        ),
    )

    driver.initialize()
    assert "MODEL 2410" in driver.identity()

    # 10-point sweep from 0 to 100 V — uses the 2410's high-voltage
    # range, which a 2400 couldn't reach.
    readings = driver.voltage_sweep(start_v=0.0, stop_v=100.0, steps=10)
    assert len(readings) == 10
    assert readings[-1].voltage == pytest.approx(100.0, rel=0.01)
    # I = V/R = 100/1500 = 66.7 mA, but capped by the 0.5 A current
    # compliance set above. 66.7 mA < 500 mA, so it passes through.
    assert readings[-1].current == pytest.approx(100.0 / 1500.0, rel=0.01)

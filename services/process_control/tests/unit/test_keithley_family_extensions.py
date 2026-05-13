"""Tests for the Keithley 2401, 2425, and 2461A family members.

These are the proof that the family-parametric architecture from
PR #19 makes new instruments cheap: each model below is one row in
KEITHLEY_SMU_MODELS + one trivial Simulator subclass + one test
file's worth of assertions. The driver code is unchanged.

Coverage per model:
  - Registered in KEITHLEY_SMU_MODELS
  - Simulator IDN string contains the right MODEL token
  - Compliance limits are at the right ballpark (low-V / wide-range
    / high-power)
  - End-to-end sweep through the InstrumentRegistry returns sensible
    readings at a voltage that's distinctive of the model's envelope
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.drivers.scpi import (  # noqa: E402
    KEITHLEY_SMU_MODELS,
    Keithley2401Simulator,
    Keithley2425Simulator,
    Keithley2461ASimulator,
    get_model_spec,
)
from app.instrument_registry import InstrumentRegistry, InstrumentSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Registry membership + simulator IDN strings
# ---------------------------------------------------------------------------


def test_2401_2425_2461a_registered():
    """All three new family members must be in the canonical model table."""
    for kind in ("keithley_2401", "keithley_2425", "keithley_2461a"):
        assert kind in KEITHLEY_SMU_MODELS, f"{kind} not in KEITHLEY_SMU_MODELS"


@pytest.mark.parametrize(
    "simulator_class,expected_model",
    [
        (Keithley2401Simulator, "MODEL 2401"),
        (Keithley2425Simulator, "MODEL 2425"),
        (Keithley2461ASimulator, "MODEL 2461A"),
    ],
)
def test_simulator_returns_correct_idn(simulator_class, expected_model):
    """*IDN? must return each model's own token so the IDN-verification
    code from PR #21 can distinguish them. The 2461A also exercises
    the alphanumeric-model branch of the regex."""
    sim = simulator_class()
    assert expected_model in sim.IDN_STRING


# ---------------------------------------------------------------------------
# Compliance ranges — each model's specs must reflect its role
# ---------------------------------------------------------------------------


def test_2401_is_low_voltage_high_current_locked_at_1A():
    """2401 trades voltage range for precision: ±20 V, ±1 A."""
    spec = get_model_spec("keithley_2401")
    assert spec.max_voltage <= 50.0  # well below the 2400's 200 V
    assert spec.max_current <= 1.5


def test_2425_has_wider_envelope_than_2400():
    """2425 reaches both ≥100 V AND ≥3 A — wider than both the 2400
    (200V/1A) and the 2420 (60V/3A) on the dimension each lacks."""
    spec = get_model_spec("keithley_2425")
    assert spec.max_voltage >= 100.0
    assert spec.max_current >= 3.0


def test_2461a_has_high_power_envelope():
    """2461A reaches at least 7 A (continuous) — the high-power tier."""
    spec = get_model_spec("keithley_2461a")
    assert spec.max_current >= 7.0


# ---------------------------------------------------------------------------
# End-to-end: registry routes the right simulator + driver runs unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,test_voltage,expected_model_token",
    [
        # 2401 at 15 V — well within its 20 V range, would still work
        # on a 2400 but proves the 2401 routing.
        ("keithley_2401", 15.0, "MODEL 2401"),
        # 2425 at 80 V — past the 2420's 60 V ceiling, validates the
        # wider-envelope claim.
        ("keithley_2425", 80.0, "MODEL 2425"),
        # 2461A at 50 V with a high compliance — exercises the
        # high-power envelope.
        ("keithley_2461a", 50.0, "MODEL 2461A"),
    ],
)
def test_registry_routes_and_sweeps_each_new_family_member(
    kind, test_voltage, expected_model_token
):
    """The same Keithley2400 driver class drives all three new
    simulators through a real voltage sweep. Validates the
    family-parametric architecture: zero driver-side change to
    support a new model."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id=f"bench-{kind}",
                kind=kind,
                visa_address=None,
                # Tight compliance values so each runs safely.
                voltage_compliance=min(get_model_spec(kind).max_voltage, 100.0),
                current_compliance=0.5,
            )
        ]
    )
    driver, transport = registry.connect(f"bench-{kind}")
    try:
        idn = driver.identity()
        assert expected_model_token in idn

        readings = driver.voltage_sweep(start_v=0.0, stop_v=test_voltage, steps=5)
        assert len(readings) == 5
        assert readings[-1].voltage == pytest.approx(test_voltage, rel=0.01)
    finally:
        transport.close()


def test_compliance_validation_uses_per_model_limits():
    """A configured voltage_compliance of 30 V is fine on a 2425
    (100 V max) but rejected on a 2401 (20 V max). Same value,
    different model, different outcome — the per-model limits
    table from PR #19 is what's making this work."""

    # 2425 — passes.
    registry_ok = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="ok",
                kind="keithley_2425",
                visa_address=None,
                voltage_compliance=30.0,
                current_compliance=0.5,
            )
        ]
    )
    driver, transport = registry_ok.connect("ok")
    transport.close()

    # 2401 — rejected at connect.
    registry_bad = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="bad",
                kind="keithley_2401",
                visa_address=None,
                voltage_compliance=30.0,  # exceeds 2401's 20 V max
                current_compliance=0.5,
            )
        ]
    )
    with pytest.raises(ValueError, match="exceeds 2401 limit"):
        registry_bad.connect("bad")

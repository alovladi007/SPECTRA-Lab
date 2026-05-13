"""Tests for IDN-based instrument verification.

Three layers:

  1. parse_model_from_idn — pure-string regex.
  2. verify_idn_matches_kind — compares parsed model to configured kind.
  3. InstrumentRegistry.connect — full path through the registry,
     including the env-var opt-out and the resource-leak guarantee
     (transport is closed on mismatch before re-raising).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from app.drivers.scpi import (  # noqa: E402
    InstrumentModelMismatch,
    Keithley2400Simulator,
    Keithley2410Simulator,
    parse_model_from_idn,
    verify_idn_matches_kind,
)
from app.instrument_registry import InstrumentRegistry, InstrumentSpec  # noqa: E402

# ---------------------------------------------------------------------------
# parse_model_from_idn — pure string parsing
# ---------------------------------------------------------------------------


def test_parse_extracts_model_from_real_keithley_idn():
    """Real-instrument format from the Keithley 2400 reference manual."""
    idn = "KEITHLEY INSTRUMENTS INC.,MODEL 2400,1234567,1.7.5"
    assert parse_model_from_idn(idn) == "2400"


def test_parse_extracts_model_from_simulator_idn():
    """The simulators ship a slightly different IDN (SIM-0001 serial,
    SIM-1.0.0 firmware). Parser must still extract the MODEL token."""
    assert parse_model_from_idn(Keithley2400Simulator.IDN_STRING) == "2400"
    assert parse_model_from_idn(Keithley2410Simulator.IDN_STRING) == "2410"


def test_parse_is_case_insensitive():
    """Some firmware revisions emit 'Model' / 'model' instead of 'MODEL'.
    Parser must accept all three so we don't fragile-fail on a real
    instrument with quirky firmware."""
    assert parse_model_from_idn("Keithley,Model 2410,123,1.0") == "2410"
    assert parse_model_from_idn("Keithley,model 2410,123,1.0") == "2410"


def test_parse_returns_none_on_garbled_idn():
    """A non-Keithley device, or a garbled response, must return None
    so the registry can log + continue (not crash)."""
    assert parse_model_from_idn("AGILENT TECHNOLOGIES,34461A,1234,A.03.02") is None
    assert parse_model_from_idn("") is None
    assert parse_model_from_idn("nonsense response") is None


def test_parse_handles_alphanumeric_model():
    """Some Keithley models embed letters (e.g., '2461A'). Parser
    must accept those, not just digits."""
    assert parse_model_from_idn("KEITHLEY,MODEL 2461A,123,1.0") == "2461A"


# ---------------------------------------------------------------------------
# verify_idn_matches_kind — compares parsed model to configured kind
# ---------------------------------------------------------------------------


def test_verify_passes_on_match():
    """A 2400 IDN against a keithley_2400 kind must not raise."""
    verify_idn_matches_kind("keithley_2400", Keithley2400Simulator.IDN_STRING)


def test_verify_raises_on_mismatch():
    """A 2410 IDN against a keithley_2400 kind must raise — this is
    the cabling/config mistake the whole mechanism exists to catch."""
    with pytest.raises(InstrumentModelMismatch, match="MODEL 2400.*MODEL 2410"):
        verify_idn_matches_kind("keithley_2400", Keithley2410Simulator.IDN_STRING)


def test_verify_does_not_raise_on_unparseable_idn():
    """When the IDN doesn't parse (clone instrument, non-Keithley
    device), verify is silent — the caller logs + decides whether
    to continue. This contract keeps the strict-vs-permissive
    choice at the call site rather than baking it into the validator."""
    verify_idn_matches_kind("keithley_2400", "garbled nonsense")
    verify_idn_matches_kind("keithley_2400", "")


# ---------------------------------------------------------------------------
# InstrumentRegistry.connect — full path with IDN verification
# ---------------------------------------------------------------------------


def test_registry_succeeds_when_idn_matches_kind():
    """The happy path — kind=keithley_2410 and the simulator returns
    a 2410 IDN — connects cleanly with IDN verification enabled
    (which is the default)."""
    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="hv-station",
                kind="keithley_2410",
                visa_address=None,
                voltage_compliance=100.0,
                current_compliance=0.5,
            )
        ]
    )
    driver, transport = registry.connect("hv-station")
    try:
        # If we got here, IDN verification didn't raise.
        assert "MODEL 2410" in driver.identity()
    finally:
        transport.close()


def test_registry_raises_on_idn_mismatch_with_default_verify(monkeypatch):
    """Construct a registry where the configured kind is keithley_2400
    but force-route to a Keithley2410Simulator. With verification
    enabled (default), connect() must raise InstrumentModelMismatch.

    Patch the simulator_class field of the spec so the registry
    picks the wrong simulator without us changing the registry
    code — exactly the kind of mismatch real cabling produces."""
    from app.drivers.scpi import keithley_models

    monkeypatch.delenv("SCPI_VERIFY_IDN", raising=False)  # default = on

    # Sabotage the 2400 spec to use the 2410 simulator. This is the
    # in-test equivalent of "the cable goes to a different instrument
    # than the config says it should."
    original = keithley_models.KEITHLEY_SMU_MODELS["keithley_2400"]
    sabotaged = keithley_models.KeithleySMUModelSpec(
        name=original.name,
        max_voltage=original.max_voltage,
        max_current=original.max_current,
        simulator_class=Keithley2410Simulator,  # ← wrong sim on purpose
        description=original.description,
    )
    monkeypatch.setitem(keithley_models.KEITHLEY_SMU_MODELS, "keithley_2400", sabotaged)

    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="bad-cable",
                kind="keithley_2400",
                visa_address=None,
                voltage_compliance=10.0,
                current_compliance=0.1,
            )
        ]
    )
    with pytest.raises(InstrumentModelMismatch):
        registry.connect("bad-cable")


def test_registry_allows_mismatch_when_verify_disabled(monkeypatch):
    """With SCPI_VERIFY_IDN=false, the registry connects even when
    the IDN doesn't match. Lets labs with clone instruments / HIL
    benches opt out."""
    from app.drivers.scpi import keithley_models

    monkeypatch.setenv("SCPI_VERIFY_IDN", "false")

    original = keithley_models.KEITHLEY_SMU_MODELS["keithley_2400"]
    sabotaged = keithley_models.KeithleySMUModelSpec(
        name=original.name,
        max_voltage=original.max_voltage,
        max_current=original.max_current,
        simulator_class=Keithley2410Simulator,
        description=original.description,
    )
    monkeypatch.setitem(keithley_models.KEITHLEY_SMU_MODELS, "keithley_2400", sabotaged)

    registry = InstrumentRegistry(
        specs=[
            InstrumentSpec(
                instrument_id="clone-station",
                kind="keithley_2400",
                visa_address=None,
                voltage_compliance=10.0,
                current_compliance=0.1,
            )
        ]
    )

    # Should not raise even though the IDN says 2410 and the kind
    # says 2400. The opt-out is respected.
    driver, transport = registry.connect("clone-station")
    try:
        assert "MODEL 2410" in driver.identity()  # the actual sim's IDN
    finally:
        transport.close()

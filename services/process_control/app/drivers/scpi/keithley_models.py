"""Keithley SourceMeter model registry.

The Keithley 2400 family is a parametric set of instruments — same
SCPI dialect, different voltage / current ranges:

    2400 — workhorse:        ±200 V, ±1.05 A
    2401 — low-voltage:      ±20  V, ±1.05 A
    2410 — high-voltage:     ±1100 V, ±1.05 A
    2420 — high-current:     ±60  V, ±3.15 A
    2425 — wider range:      ±100 V, ±3.15 A

The driver code (`Keithley2400` class) is family-compatible: same
SCPI commands work across all five. Differences live in:

  (a) Valid range of voltage / current compliance values — set
      anything past the instrument's ceiling and the real
      instrument returns a -222 "Data out of range" error.
  (b) The *IDN? response string the instrument returns, which
      tests can use as a sanity check.

This module makes both queryable. `KEITHLEY_SMU_MODELS` is the
canonical source of truth — adding a new family member is one
entry. The `InstrumentRegistry` (and the eventual auto-detection
that compares actual *IDN? against expected model) reads from here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Type

from .simulator import Keithley2400Simulator


class InstrumentModelMismatch(Exception):
    """The instrument on the wire reports a different model than configured.

    Raised by `verify_idn_matches_kind` when the *IDN? response's MODEL
    token doesn't match the kind the InstrumentRegistry was asked to
    connect. This is almost always a wiring / config mistake — the
    cable goes to the wrong instrument, or someone updated the
    instrument id but not the kind. Surfacing it as a typed exception
    lets the registry's caller distinguish this from generic transport
    errors and present a useful message to the operator.
    """


@dataclass(frozen=True)
class KeithleySMUModelSpec:
    """One row in the model table.

    `max_voltage` / `max_current` are absolute limits — the source
    can be negative, but the driver/registry should treat the
    magnitude as the cap. Real instruments enforce these via SCPI
    error -222; we validate at config time to surface the problem
    before any wire-level command flies.

    `simulator_class` is the class to instantiate in SIMULATION_MODE.
    Subclasses of Keithley2400Simulator differ only in IDN_STRING
    today; future models with materially different behavior (the
    2600 series uses TSP not SCPI, for example) would not be
    accommodated by this table — they'd need their own driver.
    """

    name: str
    max_voltage: float  # volts
    max_current: float  # amps
    simulator_class: Type[Keithley2400Simulator]
    description: str


class Keithley2410Simulator(Keithley2400Simulator):
    """SCPI simulator for the Keithley 2410. Identical SCPI surface to
    the 2400; only difference is the IDN string the *IDN? query
    returns. The 2400 simulator's physics (load-resistance V/I
    relationship, gaussian noise, compliance clamping) carries over
    unchanged — the SMU family shares electrical-measurement behavior."""

    IDN_STRING = "KEITHLEY INSTRUMENTS INC.,MODEL 2410,SIM-0001,SIM-1.0.0"


class Keithley2420Simulator(Keithley2400Simulator):
    """SCPI simulator for the Keithley 2420 (high-current variant)."""

    IDN_STRING = "KEITHLEY INSTRUMENTS INC.,MODEL 2420,SIM-0001,SIM-1.0.0"


class Keithley2401Simulator(Keithley2400Simulator):
    """SCPI simulator for the Keithley 2401 — low-voltage 2400 sibling.

    The 2401 trades the 2400's ±200 V range for a tighter ±20 V at the
    same ±1.05 A current envelope. Useful when low-voltage precision
    matters more than headroom (small-signal MOSFET I-V, thermocouple
    sourcing, low-V solar-cell J-V).
    """

    IDN_STRING = "KEITHLEY INSTRUMENTS INC.,MODEL 2401,SIM-0001,SIM-1.0.0"


class Keithley2425Simulator(Keithley2400Simulator):
    """SCPI simulator for the Keithley 2425 — wider-envelope 2400.

    Reaches both 100 V and 3 A, sitting between the 2400 (200 V / 1 A)
    and the 2420 (60 V / 3 A). The everyday do-it-all bench tool when
    a lab keeps just one SMU.
    """

    IDN_STRING = "KEITHLEY INSTRUMENTS INC.,MODEL 2425,SIM-0001,SIM-1.0.0"


class Keithley2461ASimulator(Keithley2400Simulator):
    """SCPI simulator for the Keithley 2461A — modern high-power successor.

    Reaches ±100 V and ±10 A pulsed (±7 A continuous), with the same
    SCPI surface area. Common in modern power-electronics and battery-
    test labs. The 'A' suffix is intentional — preserved through the
    parser's alphanumeric-model regex.
    """

    IDN_STRING = "KEITHLEY INSTRUMENTS INC.,MODEL 2461A,SIM-0001,SIM-1.0.0"


# Canonical model table. Add a new family member by adding one row.
# Voltage / current maxima taken from the Keithley 2400-Series Reference
# Manual (Document Number: 2400-901-01 Rev. K), section "Source/measure
# capabilities":
KEITHLEY_SMU_MODELS: Dict[str, KeithleySMUModelSpec] = {
    "keithley_2400": KeithleySMUModelSpec(
        name="2400",
        max_voltage=200.0,
        max_current=1.05,
        simulator_class=Keithley2400Simulator,
        description="General-purpose SourceMeter (±200 V / ±1 A)",
    ),
    "keithley_2401": KeithleySMUModelSpec(
        name="2401",
        max_voltage=20.0,
        max_current=1.05,
        simulator_class=Keithley2401Simulator,
        description="Low-voltage SourceMeter (±20 V / ±1 A)",
    ),
    "keithley_2410": KeithleySMUModelSpec(
        name="2410",
        max_voltage=1100.0,
        max_current=1.05,
        simulator_class=Keithley2410Simulator,
        description="High-voltage SourceMeter (±1100 V / ±1 A)",
    ),
    "keithley_2420": KeithleySMUModelSpec(
        name="2420",
        max_voltage=60.0,
        max_current=3.15,
        simulator_class=Keithley2420Simulator,
        description="High-current SourceMeter (±60 V / ±3 A)",
    ),
    "keithley_2425": KeithleySMUModelSpec(
        name="2425",
        max_voltage=100.0,
        max_current=3.15,
        simulator_class=Keithley2425Simulator,
        description="Wider-envelope SourceMeter (±100 V / ±3 A)",
    ),
    "keithley_2461a": KeithleySMUModelSpec(
        name="2461A",
        max_voltage=100.0,
        max_current=10.0,
        simulator_class=Keithley2461ASimulator,
        description="High-power SourceMeter (±100 V / ±10 A pulsed)",
    ),
}


def get_model_spec(kind: str) -> KeithleySMUModelSpec:
    """Look up a model spec by kind. Raises KeyError if unsupported."""
    if kind not in KEITHLEY_SMU_MODELS:
        raise KeyError(
            f"Unknown Keithley SMU kind {kind!r}; supported: "
            f"{sorted(KEITHLEY_SMU_MODELS.keys())}"
        )
    return KEITHLEY_SMU_MODELS[kind]


def validate_compliance_against_model(
    kind: str, voltage_compliance: float, current_compliance: float
) -> None:
    """Raise ValueError if compliance values exceed the model's limits.

    Surfaces the problem at config-load time, before any SCPI
    command goes over the wire. A real instrument would return
    error -222 "Data out of range"; we'd rather not even try.
    """
    spec = get_model_spec(kind)
    if abs(voltage_compliance) > spec.max_voltage:
        raise ValueError(
            f"voltage_compliance={voltage_compliance} V exceeds {spec.name} "
            f"limit ({spec.max_voltage} V)"
        )
    if abs(current_compliance) > spec.max_current:
        raise ValueError(
            f"current_compliance={current_compliance} A exceeds {spec.name} "
            f"limit ({spec.max_current} A)"
        )


# ---------------------------------------------------------------------------
# IDN parsing + verification
# ---------------------------------------------------------------------------

# Match "MODEL nnnn" in a Keithley IDN response. The real-instrument
# format is:
#     "KEITHLEY INSTRUMENTS INC.,MODEL 2400,1234567,1.7.5"
# Some firmware revisions emit "Keithley Instruments, Inc." (mixed case)
# or omit the comma between fields, so the regex is permissive about
# surrounding whitespace and case-insensitive.
_MODEL_TOKEN_RE = re.compile(r"\bMODEL\s+([0-9A-Z]+)\b", re.IGNORECASE)


def parse_model_from_idn(idn: str) -> Optional[str]:
    """Extract the MODEL token from a Keithley *IDN? response.

    Returns the bare model number ("2400", "2410", ...) or None if
    the IDN doesn't contain a recognizable MODEL token (clone
    instruments, non-Keithley devices accidentally on the LAN, garbled
    response from a misconfigured serial transport).
    """
    match = _MODEL_TOKEN_RE.search(idn)
    return match.group(1) if match else None


def verify_idn_matches_kind(kind: str, idn: str) -> None:
    """Raise InstrumentModelMismatch if the on-wire *IDN? doesn't
    match the configured kind.

    Treats an unparseable IDN as a warning condition handled by the
    caller (we log it but don't raise) — clone / non-standard
    instruments do exist in real labs, and we don't want to refuse
    to talk to them. A successful parse that *disagrees* with the
    configured kind, on the other hand, is almost always a cabling
    or config mistake; surface it loudly.
    """
    expected = get_model_spec(kind).name
    detected = parse_model_from_idn(idn)
    if detected is None:
        # Caller decides whether to log / continue / fail. Returning
        # None here keeps the strict-vs-permissive choice at the
        # call site rather than baking it into this validator.
        return
    if detected != expected:
        raise InstrumentModelMismatch(
            f"Configured kind={kind!r} expects MODEL {expected}, but *IDN? "
            f"on the wire returned MODEL {detected}. Likely a cabling or "
            f"config mistake — either fix the INSTRUMENT_<ID>_KIND env var "
            f"or check which instrument the VISA address points at."
        )

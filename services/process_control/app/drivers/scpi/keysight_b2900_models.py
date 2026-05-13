"""Keysight B2900 SMU model registry.

Same parametric-family pattern as `keithley_models.py`, but for the
B2900 series:

    B2901A — 1-ch, 21 V / 3 A (210 V / 1.5 A pulse), 6.5-digit
    B2902A — 2-ch B2901A
    B2911A — 1-ch, same envelope, screen + standalone
    B2912A — 2-ch B2911A
    B2961A — 1-ch low-noise variant, 200 V / 3 A
    B2962A — 2-ch B2961A

The driver code (`KeysightB2900` class) is family-compatible: same
SCPI commands across all six. The differences live in:

  (a) Valid voltage / current envelope — same surfacing-at-config-
      time pattern as the Keithley family: a B2901A configured with
      voltage_compliance=300 V should raise BEFORE any SCPI runs.
  (b) The *IDN? response, which lacks the "MODEL" token the
      Keithley family uses — for the B2900 the model is just the
      second comma-separated field. `parse_keysight_model_from_idn`
      handles that.
  (c) The simulator's IDN_STRING — each simulator subclass
      advertises its own model.

Why this isn't merged with `keithley_models.py`
-----------------------------------------------
The two families share a *shape* (kind → spec → simulator class +
limits + IDN-parse) but not a SCPI dialect, an IDN format, or even
a driver class. Tucking both into one module would force shared
state through generic types and weaken the "this is the Keithley
table; that is the Keysight table" mental model. Keep them
sibling modules; add a third for the next vendor family if/when
TI/R&S/Tektronix SMU support lands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Type

from .keysight_b2900_simulator import KeysightB2900Simulator


class InstrumentModelMismatch(Exception):
    """The instrument on the wire reports a different model than configured.

    Same role as the Keithley counterpart; defined separately to keep
    the family modules independent. If a future generalization unifies
    them, this would become a re-export of a shared exception.
    """


@dataclass(frozen=True)
class KeysightB2900ModelSpec:
    """One row in the B2900 model table.

    Limits taken from the B2900 Series Operation Manual, table
    "Source and measurement ratings". `max_voltage` / `max_current`
    are the continuous (DC) envelope; pulse mode reaches higher but
    the platform doesn't drive pulse mode yet, so the conservative
    DC limit is what we validate against.
    """

    name: str
    max_voltage: float  # volts, continuous
    max_current: float  # amps, continuous
    simulator_class: Type[KeysightB2900Simulator]
    description: str
    channels: int = 1


class KeysightB2901ASimulator(KeysightB2900Simulator):
    """B2901A — base 1-channel B2900. Default IDN matches the parent."""

    IDN_STRING = "Keysight Technologies,B2901A,SIM-0001,1.0.0-SIM"


class KeysightB2902ASimulator(KeysightB2900Simulator):
    """B2902A — 2-channel sibling of the B2901A. Same SCPI dialect;
    full multi-channel routing is not yet modeled in the simulator
    (driver tests don't exercise it)."""

    IDN_STRING = "Keysight Technologies,B2902A,SIM-0001,1.0.0-SIM"


class KeysightB2911ASimulator(KeysightB2900Simulator):
    """B2911A — same envelope as the B2901A, screen + standalone use."""

    IDN_STRING = "Keysight Technologies,B2911A,SIM-0001,1.0.0-SIM"


class KeysightB2912ASimulator(KeysightB2900Simulator):
    """B2912A — 2-channel B2911A."""

    IDN_STRING = "Keysight Technologies,B2912A,SIM-0001,1.0.0-SIM"


class KeysightB2961ASimulator(KeysightB2900Simulator):
    """B2961A — low-noise high-power variant. 200 V / 3 A continuous."""

    IDN_STRING = "Keysight Technologies,B2961A,SIM-0001,1.0.0-SIM"


class KeysightB2962ASimulator(KeysightB2900Simulator):
    """B2962A — 2-channel B2961A."""

    IDN_STRING = "Keysight Technologies,B2962A,SIM-0001,1.0.0-SIM"


# Canonical model table. Add a new family member by adding one row.
KEYSIGHT_B2900_MODELS: Dict[str, KeysightB2900ModelSpec] = {
    "keysight_b2901a": KeysightB2900ModelSpec(
        name="B2901A",
        max_voltage=21.0,
        max_current=3.0,
        simulator_class=KeysightB2901ASimulator,
        description="Precision SMU (21 V / 3 A, 1-ch)",
        channels=1,
    ),
    "keysight_b2902a": KeysightB2900ModelSpec(
        name="B2902A",
        max_voltage=21.0,
        max_current=3.0,
        simulator_class=KeysightB2902ASimulator,
        description="Precision SMU (21 V / 3 A, 2-ch)",
        channels=2,
    ),
    "keysight_b2911a": KeysightB2900ModelSpec(
        name="B2911A",
        max_voltage=21.0,
        max_current=3.0,
        simulator_class=KeysightB2911ASimulator,
        description="Precision SMU, screen + standalone (21 V / 3 A, 1-ch)",
        channels=1,
    ),
    "keysight_b2912a": KeysightB2900ModelSpec(
        name="B2912A",
        max_voltage=21.0,
        max_current=3.0,
        simulator_class=KeysightB2912ASimulator,
        description="Precision SMU, screen + standalone (21 V / 3 A, 2-ch)",
        channels=2,
    ),
    "keysight_b2961a": KeysightB2900ModelSpec(
        name="B2961A",
        max_voltage=200.0,
        max_current=3.0,
        simulator_class=KeysightB2961ASimulator,
        description="Low-noise high-power SMU (200 V / 3 A, 1-ch)",
        channels=1,
    ),
    "keysight_b2962a": KeysightB2900ModelSpec(
        name="B2962A",
        max_voltage=200.0,
        max_current=3.0,
        simulator_class=KeysightB2962ASimulator,
        description="Low-noise high-power SMU (200 V / 3 A, 2-ch)",
        channels=2,
    ),
}


def get_b2900_model_spec(kind: str) -> KeysightB2900ModelSpec:
    """Look up a B2900 spec by kind. Raises KeyError if unsupported."""
    if kind not in KEYSIGHT_B2900_MODELS:
        raise KeyError(
            f"Unknown Keysight B2900 kind {kind!r}; supported: "
            f"{sorted(KEYSIGHT_B2900_MODELS.keys())}"
        )
    return KEYSIGHT_B2900_MODELS[kind]


def validate_compliance_against_b2900(
    kind: str, voltage_compliance: float, current_compliance: float
) -> None:
    """Raise ValueError if compliance values exceed the model's limits.

    Same role as `validate_compliance_against_model` for the Keithley
    family — surface the problem at config-load time before any SCPI
    command flies.
    """
    spec = get_b2900_model_spec(kind)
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
#
# B2900 IDN format differs structurally from the Keithley shape — there's
# no "MODEL" token, and the vendor field can be "Keysight Technologies"
# (post-2014) or "Agilent Technologies" (pre-2014 / older firmware on the
# same hardware). The model itself is the second comma-separated field.
#
# Example IDNs encountered in the wild:
#   "Keysight Technologies,B2901A,MY12345678,1.2.3-1.0.0-2.0"
#   "Agilent Technologies,B2902A,MY00000001,1.0.0"
#
# Our parser pulls the second field (stripped) and accepts it as the
# model name; verification compares against the spec's `name`.


def parse_keysight_model_from_idn(idn: str) -> Optional[str]:
    """Extract the model token from a Keysight B2900 *IDN?.

    Returns the bare model string ("B2901A", "B2902A", ...) or None
    if the IDN is malformed (no comma, single token, etc.). Casing is
    preserved from the IDN — real instruments emit the official
    capitalization, so this is the natural form to compare against
    spec.name.
    """
    if "," not in idn:
        return None
    parts = [p.strip() for p in idn.split(",")]
    if len(parts) < 2 or not parts[1]:
        return None
    return parts[1]


def verify_b2900_idn_matches_kind(kind: str, idn: str) -> None:
    """Raise InstrumentModelMismatch on disagreement; silent on
    unparseable IDN (clone instruments, mangled response).

    Same permissive-on-unparseable policy as the Keithley counterpart:
    we don't want to refuse to talk to a clone B2900, but if the
    parsed model disagrees with the configured kind, that's a wiring
    or config bug and surfacing it as a typed exception is the right
    call.
    """
    expected = get_b2900_model_spec(kind).name
    detected = parse_keysight_model_from_idn(idn)
    if detected is None:
        return
    if detected.upper() != expected.upper():
        raise InstrumentModelMismatch(
            f"Configured kind={kind!r} expects model {expected}, but *IDN? "
            f"on the wire returned model {detected}. Likely a cabling or "
            f"config mistake — either fix the INSTRUMENT_<ID>_KIND env var "
            f"or check which instrument the VISA address points at."
        )

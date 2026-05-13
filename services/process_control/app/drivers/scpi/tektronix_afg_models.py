"""Tektronix AFG31000 model registry.

Same parametric-family pattern as `keithley_models.py` and
`keysight_b2900_models.py`, but for the AFG31000 series. Family
members differ in max frequency (the model number's middle digits
encode it: AFG31xYY where YY is the frequency in MHz) and channel
count (the trailing digit: 1 = single-channel, 2 = dual-channel):

    AFG31021 — 1-ch, 25 MHz
    AFG31022 — 2-ch, 25 MHz
    AFG31051 — 1-ch, 50 MHz
    AFG31052 — 2-ch, 50 MHz
    AFG31101 — 1-ch, 100 MHz
    AFG31102 — 2-ch, 100 MHz
    AFG31151 — 1-ch, 150 MHz
    AFG31152 — 2-ch, 150 MHz
    AFG31251 — 1-ch, 250 MHz
    AFG31252 — 2-ch, 250 MHz

The driver code (`TektronixAFG31000` class) is family-compatible:
the SCPI dialect is identical across all ten variants. The differences
that the registry needs to know:

  (a) Max frequency — passing a frequency above the model's limit
      causes the real instrument to clamp + queue error -222 "Data
      out of range". We surface that as a Python ValueError at
      config-load time, before any SCPI command flies.
  (b) Max amplitude — the AFG31000 family is rated at 10 Vpp into
      50 Ω, 20 Vpp into high-Z. Same value across the family, but
      kept in the model spec for completeness and future variation.
  (c) Channel count — 1 or 2. Today's driver only addresses channel 1;
      dual-channel routing is a future extension.
  (d) IDN string — each simulator subclass advertises its own model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Type

from .tektronix_afg_simulator import TektronixAFG31000Simulator


class InstrumentModelMismatch(Exception):
    """The instrument on the wire reports a different model than configured.

    Same role as the Keithley / Keysight counterparts; defined separately
    to keep the family modules independent.
    """


@dataclass(frozen=True)
class TektronixAFGModelSpec:
    """One row in the AFG31000 model table.

    `max_frequency_hz` is the model's marquee number — the limit beyond
    which the real instrument clamps + errors. `max_amplitude_vpp` is
    the maximum peak-to-peak amplitude in Vpp; the family is rated
    10 Vpp into 50 Ω. (High-Z output doubles this to 20 Vpp on the
    DUT, but we validate against the 50 Ω rating since amplitude is
    set in the configured VOLT:UNIT, not output-impedance-corrected.)
    """

    name: str
    max_frequency_hz: float
    max_amplitude_vpp: float
    simulator_class: Type[TektronixAFG31000Simulator]
    description: str
    channels: int = 1


class AFG31021Simulator(TektronixAFG31000Simulator):
    """AFG31021 — 1-ch, 25 MHz. Entry-level model."""

    IDN_STRING = "TEKTRONIX,AFG31021,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31022Simulator(TektronixAFG31000Simulator):
    """AFG31022 — 2-ch sibling of the AFG31021."""

    IDN_STRING = "TEKTRONIX,AFG31022,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31051Simulator(TektronixAFG31000Simulator):
    """AFG31051 — 1-ch, 50 MHz. Common bench default."""

    IDN_STRING = "TEKTRONIX,AFG31051,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31052Simulator(TektronixAFG31000Simulator):
    """AFG31052 — 2-ch sibling of the AFG31051. The simulator base
    class's default IDN matches this model."""

    IDN_STRING = "TEKTRONIX,AFG31052,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31101Simulator(TektronixAFG31000Simulator):
    """AFG31101 — 1-ch, 100 MHz."""

    IDN_STRING = "TEKTRONIX,AFG31101,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31102Simulator(TektronixAFG31000Simulator):
    """AFG31102 — 2-ch, 100 MHz."""

    IDN_STRING = "TEKTRONIX,AFG31102,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31151Simulator(TektronixAFG31000Simulator):
    """AFG31151 — 1-ch, 150 MHz."""

    IDN_STRING = "TEKTRONIX,AFG31151,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31152Simulator(TektronixAFG31000Simulator):
    """AFG31152 — 2-ch, 150 MHz."""

    IDN_STRING = "TEKTRONIX,AFG31152,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31251Simulator(TektronixAFG31000Simulator):
    """AFG31251 — 1-ch, 250 MHz. Top of the family."""

    IDN_STRING = "TEKTRONIX,AFG31251,SIM-0001,FIRMWARE-1.0.0-SIM"


class AFG31252Simulator(TektronixAFG31000Simulator):
    """AFG31252 — 2-ch, 250 MHz. Flagship dual-channel."""

    IDN_STRING = "TEKTRONIX,AFG31252,SIM-0001,FIRMWARE-1.0.0-SIM"


# Canonical model table. Add a new family member by adding one row.
# Frequency / amplitude limits taken from the AFG31000 Series
# Specification, table "Frequency range" and "Output amplitude".
TEKTRONIX_AFG_MODELS: Dict[str, TektronixAFGModelSpec] = {
    "tektronix_afg31021": TektronixAFGModelSpec(
        name="AFG31021",
        max_frequency_hz=25e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31021Simulator,
        description="AFG, 25 MHz, 1-ch",
        channels=1,
    ),
    "tektronix_afg31022": TektronixAFGModelSpec(
        name="AFG31022",
        max_frequency_hz=25e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31022Simulator,
        description="AFG, 25 MHz, 2-ch",
        channels=2,
    ),
    "tektronix_afg31051": TektronixAFGModelSpec(
        name="AFG31051",
        max_frequency_hz=50e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31051Simulator,
        description="AFG, 50 MHz, 1-ch",
        channels=1,
    ),
    "tektronix_afg31052": TektronixAFGModelSpec(
        name="AFG31052",
        max_frequency_hz=50e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31052Simulator,
        description="AFG, 50 MHz, 2-ch",
        channels=2,
    ),
    "tektronix_afg31101": TektronixAFGModelSpec(
        name="AFG31101",
        max_frequency_hz=100e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31101Simulator,
        description="AFG, 100 MHz, 1-ch",
        channels=1,
    ),
    "tektronix_afg31102": TektronixAFGModelSpec(
        name="AFG31102",
        max_frequency_hz=100e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31102Simulator,
        description="AFG, 100 MHz, 2-ch",
        channels=2,
    ),
    "tektronix_afg31151": TektronixAFGModelSpec(
        name="AFG31151",
        max_frequency_hz=150e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31151Simulator,
        description="AFG, 150 MHz, 1-ch",
        channels=1,
    ),
    "tektronix_afg31152": TektronixAFGModelSpec(
        name="AFG31152",
        max_frequency_hz=150e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31152Simulator,
        description="AFG, 150 MHz, 2-ch",
        channels=2,
    ),
    "tektronix_afg31251": TektronixAFGModelSpec(
        name="AFG31251",
        max_frequency_hz=250e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31251Simulator,
        description="AFG, 250 MHz, 1-ch",
        channels=1,
    ),
    "tektronix_afg31252": TektronixAFGModelSpec(
        name="AFG31252",
        max_frequency_hz=250e6,
        max_amplitude_vpp=10.0,
        simulator_class=AFG31252Simulator,
        description="AFG, 250 MHz, 2-ch",
        channels=2,
    ),
}


def get_afg_model_spec(kind: str) -> TektronixAFGModelSpec:
    """Look up an AFG31000 spec by kind. Raises KeyError if unsupported."""
    if kind not in TEKTRONIX_AFG_MODELS:
        raise KeyError(
            f"Unknown Tektronix AFG kind {kind!r}; supported: "
            f"{sorted(TEKTRONIX_AFG_MODELS.keys())}"
        )
    return TEKTRONIX_AFG_MODELS[kind]


def validate_settings_against_afg_model(
    kind: str,
    *,
    max_frequency_hz: Optional[float] = None,
    max_amplitude_vpp: Optional[float] = None,
) -> None:
    """Raise ValueError if any provided setting exceeds the model's limit.

    Validates only the settings the caller cares about — pass `None` for
    a field to skip its check. Surfaces the problem at config-load time
    before any SCPI command flies. A real instrument would clamp and
    queue error -222 "Data out of range"; we'd rather not even try.
    """
    spec = get_afg_model_spec(kind)
    if max_frequency_hz is not None and max_frequency_hz > spec.max_frequency_hz:
        raise ValueError(
            f"frequency={max_frequency_hz} Hz exceeds {spec.name} limit "
            f"({spec.max_frequency_hz:.0f} Hz)"
        )
    if max_amplitude_vpp is not None and max_amplitude_vpp > spec.max_amplitude_vpp:
        raise ValueError(
            f"amplitude={max_amplitude_vpp} Vpp exceeds {spec.name} limit "
            f"({spec.max_amplitude_vpp} Vpp)"
        )


# ---------------------------------------------------------------------------
# IDN parsing + verification
# ---------------------------------------------------------------------------
#
# AFG31000 IDN format:
#   "TEKTRONIX,AFG31052,B040123,FIRMWARE-1.6.2-2.3"
#
# Model is the second comma-separated field, like the Keysight B2900
# but with a Tektronix vendor prefix. Tektronix occasionally uses
# "TEKTRONIX," in older firmware and "Tektronix,Inc." in newer; the
# parser ignores the vendor token entirely.


def parse_afg_model_from_idn(idn: str) -> Optional[str]:
    """Extract the model token ("AFG31052", "AFG31021", ...) from a
    Tektronix *IDN? string. Returns None if the IDN is malformed."""
    if "," not in idn:
        return None
    parts = [p.strip() for p in idn.split(",")]
    if len(parts) < 2 or not parts[1]:
        return None
    return parts[1]


def verify_afg_idn_matches_kind(kind: str, idn: str) -> None:
    """Raise InstrumentModelMismatch if the on-wire *IDN? disagrees with
    the configured kind. Permissive on unparseable IDN (same policy as
    the Keithley / Keysight verifiers)."""
    expected = get_afg_model_spec(kind).name
    detected = parse_afg_model_from_idn(idn)
    if detected is None:
        return
    if detected.upper() != expected.upper():
        raise InstrumentModelMismatch(
            f"Configured kind={kind!r} expects model {expected}, but *IDN? "
            f"on the wire returned model {detected}. Likely a cabling or "
            f"config mistake — either fix the INSTRUMENT_<ID>_KIND env var "
            f"or check which instrument the VISA address points at."
        )

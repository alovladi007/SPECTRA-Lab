"""SCPI instrument drivers.

SCPI (Standard Commands for Programmable Instruments — SCPI 1999.0) is
the lingua franca of benchtop electrical-characterization instruments
used in semi labs: SourceMeters (Keithley 2400/2600 series), DMMs
(Keysight 34461A), function generators (Tektronix AFG31000), curve
tracers, semiconductor parameter analyzers, etc.

This module provides the platform's first real-instrument driver
layer. The architecture deliberately separates three concerns:

  transport.py     — abstract `SCPITransport` interface + in-memory
                     test transport.
  visa_transport.py — production transport backed by pyvisa.
                     Talks to real instruments over TCP/socket,
                     USB-TMC, or GPIB depending on the VISA address.

  keithley_2400.py — driver for the Keithley 2400 SourceMeter. The 2400
                     is the workhorse of semiconductor I-V
                     characterization (4-quadrant source-and-measure of
                     V and I, up to 200V / 1A). High-fidelity SCPI
                     dialect; what works here ports cleanly to the
                     2401/2410/2420 within the same family.

  simulator.py  — protocol-faithful SCPI simulator. Lets every driver
                  test exercise the real command/response shape without
                  needing physical hardware. The simulator implements
                  the same SCPI commands the real instrument speaks; a
                  test that passes against the sim is a strong signal
                  that the wire-level conversation is right.

Why this is the wedge for a fab platform
----------------------------------------
A reliability/yield platform without instrument integration is a
spreadsheet. Every fab tool the customer has runs SCPI, GPIB, OPC-UA,
or SECS/GEM — and SCPI is the easiest place to start because the
hardware is benchtop, cheap, and the protocol is text-based. Landing
a clean SCPI layer is the foundation that lets every subsequent
driver — and every benchtop-instrument integration in the lab — slot
in without re-litigating the architecture.

Public API
----------
- `Keithley2400` — driver class.
- `Keithley2400Simulator` — protocol-faithful test sim.
- `SCPITransport` — abstract transport ("connection") interface.
- `InMemoryTransport` — talks to the simulator in-process; used by tests.
- `VisaTransport` — production transport via pyvisa (TCP/USB/GPIB).
- `SCPIError` — base exception for protocol-level errors.
"""

from .agilent_34461a import (
    Agilent34461A,
    Agilent34461AConfig,
    MeasureFunction,
)
from .agilent_simulator import Agilent34461ASimulator
from .keithley_2400 import (
    Keithley2400,
    Keithley2400Config,
    MeasurementReading,
    OutputState,
    SenseFunction,
    SourceFunction,
)
from .keithley_models import (
    KEITHLEY_SMU_MODELS,
    InstrumentModelMismatch,
    Keithley2401Simulator,
    Keithley2410Simulator,
    Keithley2420Simulator,
    Keithley2425Simulator,
    Keithley2461ASimulator,
    KeithleySMUModelSpec,
    get_model_spec,
    parse_model_from_idn,
    validate_compliance_against_model,
    verify_idn_matches_kind,
)
from .keysight_b2900 import KeysightB2900, KeysightB2900Config
from .keysight_b2900_models import (
    KEYSIGHT_B2900_MODELS,
    KeysightB2900ModelSpec,
    KeysightB2901ASimulator,
    KeysightB2902ASimulator,
    KeysightB2911ASimulator,
    KeysightB2912ASimulator,
    KeysightB2961ASimulator,
    KeysightB2962ASimulator,
    get_b2900_model_spec,
    parse_keysight_model_from_idn,
    validate_compliance_against_b2900,
    verify_b2900_idn_matches_kind,
)
from .keysight_b2900_simulator import KeysightB2900Simulator
from .simulator import Keithley2400Simulator
from .tektronix_afg31000 import (
    OutputImpedance,
    TektronixAFG31000,
    TektronixAFG31000Config,
    VoltageUnit,
    Waveform,
)
from .tektronix_afg_models import (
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
    TEKTRONIX_AFG_MODELS,
    TektronixAFGModelSpec,
    get_afg_model_spec,
    parse_afg_model_from_idn,
    validate_settings_against_afg_model,
    verify_afg_idn_matches_kind,
)
from .tektronix_afg_simulator import TektronixAFG31000Simulator
from .transport import InMemoryTransport, SCPIError, SCPITransport
from .visa_transport import VisaTransport

__all__ = [
    "AFG31021Simulator",
    "AFG31022Simulator",
    "AFG31051Simulator",
    "AFG31052Simulator",
    "AFG31101Simulator",
    "AFG31102Simulator",
    "AFG31151Simulator",
    "AFG31152Simulator",
    "AFG31251Simulator",
    "AFG31252Simulator",
    "Agilent34461A",
    "Agilent34461AConfig",
    "Agilent34461ASimulator",
    "InMemoryTransport",
    "InstrumentModelMismatch",
    "KEITHLEY_SMU_MODELS",
    "KEYSIGHT_B2900_MODELS",
    "Keithley2400",
    "Keithley2400Config",
    "Keithley2400Simulator",
    "Keithley2401Simulator",
    "Keithley2410Simulator",
    "Keithley2420Simulator",
    "Keithley2425Simulator",
    "Keithley2461ASimulator",
    "KeithleySMUModelSpec",
    "KeysightB2900",
    "KeysightB2900Config",
    "KeysightB2900ModelSpec",
    "KeysightB2900Simulator",
    "KeysightB2901ASimulator",
    "KeysightB2902ASimulator",
    "KeysightB2911ASimulator",
    "KeysightB2912ASimulator",
    "KeysightB2961ASimulator",
    "KeysightB2962ASimulator",
    "MeasureFunction",
    "MeasurementReading",
    "OutputImpedance",
    "OutputState",
    "SCPIError",
    "SCPITransport",
    "SenseFunction",
    "SourceFunction",
    "TEKTRONIX_AFG_MODELS",
    "TektronixAFG31000",
    "TektronixAFG31000Config",
    "TektronixAFG31000Simulator",
    "TektronixAFGModelSpec",
    "VisaTransport",
    "VoltageUnit",
    "Waveform",
    "get_afg_model_spec",
    "get_b2900_model_spec",
    "get_model_spec",
    "parse_afg_model_from_idn",
    "parse_keysight_model_from_idn",
    "parse_model_from_idn",
    "validate_compliance_against_b2900",
    "validate_compliance_against_model",
    "validate_settings_against_afg_model",
    "verify_afg_idn_matches_kind",
    "verify_b2900_idn_matches_kind",
    "verify_idn_matches_kind",
]

"""SCPI instrument drivers.

SCPI (Standard Commands for Programmable Instruments — SCPI 1999.0) is
the lingua franca of benchtop electrical-characterization instruments
used in semi labs: SourceMeters (Keithley 2400/2600 series), DMMs
(Keysight 34461A), function generators (Tektronix AFG31000), curve
tracers, semiconductor parameter analyzers, etc.

This module provides the platform's first real-instrument driver
layer. The architecture deliberately separates three concerns:

  transport.py  — bytes on the wire. Today an in-memory transport for
                  tests; a `pyvisa` transport for production hardware
                  is the next addition (`pip install pyvisa-py` works
                  driver-free over TCP/socket, Ethernet, USB-TMC, GPIB).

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
- `SCPIError` — base exception for protocol-level errors.
"""

from .keithley_2400 import (
    Keithley2400,
    Keithley2400Config,
    MeasurementReading,
    OutputState,
    SenseFunction,
    SourceFunction,
)
from .simulator import Keithley2400Simulator
from .transport import InMemoryTransport, SCPIError, SCPITransport

__all__ = [
    "InMemoryTransport",
    "Keithley2400",
    "Keithley2400Config",
    "Keithley2400Simulator",
    "MeasurementReading",
    "OutputState",
    "SCPIError",
    "SCPITransport",
    "SenseFunction",
    "SourceFunction",
]

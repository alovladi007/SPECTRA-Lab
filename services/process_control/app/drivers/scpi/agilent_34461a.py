"""Agilent (now Keysight) 34461A 6½-digit benchtop DMM driver.

Different vendor, different instrument category from the Keithley 2400
family that's the only thing this module previously supported. The
34461A is a DMM — it measures voltage / current / resistance / etc.,
it does NOT source. That makes it a different abstraction from a
SourceMeter, hence a separate driver class.

What we share with the Keithley driver:
  - The SCPITransport abstraction (InMemoryTransport for tests,
    VisaTransport for real hardware).
  - The SCPIError exception type.
  - Lifecycle pattern: instantiate-with-transport, call initialize(),
    then operation methods; close transport when done.
  - Same `system_error()` / `_raise_if_error` convention.

What's different:
  - No source / output / compliance — a DMM doesn't drive.
  - `measure_voltage_dc()` / `measure_current_dc()` / `measure_resistance()`
    return a single float (the measurement), not a (V, I) tuple.
  - The 34461A is part of a larger family of Agilent DMMs (34410A,
    34411A, 34465A, 34470A) sharing the same SCPI dialect with
    different precision / range envelopes. The same family-parametric
    pattern from `keithley_models.py` would apply once additional
    DMMs land — for now we just ship the 34461A.

SCPI dialect notes
------------------

  *IDN?               -> "Agilent Technologies,34461A,<serial>,A.03.02-...-<rev>"
                         (newer firmware says "Keysight Technologies"; the
                         IDN parser handles both vendors.)

  *RST                -> factory reset
  *CLS                -> clear error queue

  :CONF:VOLT:DC <range>            -> configure DC voltage mode + range
  :CONF:CURR:DC <range>            -> configure DC current mode + range
  :CONF:RES <range>                -> configure resistance mode + range

  :SENS:VOLT:DC:NPLC <nplc>        -> integration time (0.02–100 NPLC)
  :SENS:VOLT:DC:RANG:AUTO ON/OFF   -> auto-ranging

  :READ?                           -> trigger a measurement and read
  :MEAS:VOLT:DC? [<range>]         -> one-shot configure + measure

  :SYST:ERR?                       -> next error from the queue
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .transport import SCPIError, SCPITransport


class MeasureFunction(str, Enum):
    """What the DMM is configured to measure."""

    VOLTAGE_DC = "VOLT:DC"
    VOLTAGE_AC = "VOLT:AC"
    CURRENT_DC = "CURR:DC"
    CURRENT_AC = "CURR:AC"
    RESISTANCE = "RES"
    FREQUENCY = "FREQ"
    PERIOD = "PER"


@dataclass(frozen=True)
class Agilent34461AConfig:
    """Static configuration for the 34461A driver.

    `nplc` controls integration time — 1.0 NPLC is the factory default
    (16.7 ms @ 60 Hz, the right setting for most lab measurements).
    Faster (0.02 NPLC) gives ~1 kHz reading rate at the cost of noise;
    slower (100 NPLC) gives best accuracy.

    `auto_range` is True by default — the DMM picks the appropriate
    range per measurement. Explicit ranges (set via measurement-method
    arguments) override this for specific reads.
    """

    nplc: float = 1.0
    auto_range: bool = True


class Agilent34461A:
    """High-level driver for the Agilent 34461A DMM.

    Construct with an open `SCPITransport`. Call `initialize()` to
    apply the configuration. Then call any of the `measure_*` methods.

    Example
    -------
    >>> from services.process_control.app.drivers.scpi import (
    ...     Agilent34461A, Agilent34461ASimulator, InMemoryTransport
    ... )
    >>> sim = Agilent34461ASimulator()
    >>> driver = Agilent34461A(InMemoryTransport(sim))
    >>> driver.initialize()
    >>> driver.identity().startswith("Agilent Technologies,34461A")  # or Keysight
    True
    >>> v = driver.measure_voltage_dc()
    >>> -10.0 < v < 10.0  # the sim returns small voltages by default
    True
    """

    def __init__(
        self, transport: SCPITransport, config: Optional[Agilent34461AConfig] = None
    ) -> None:
        self._transport = transport
        self._config = config or Agilent34461AConfig()
        self._initialized = False

    # ------------------------------------------------------------------
    # Identity + lifecycle
    # ------------------------------------------------------------------

    def identity(self) -> str:
        """Return *IDN?. The 34461A's IDN starts with either 'Agilent
        Technologies' (pre-2014 firmware) or 'Keysight Technologies'
        (post-2014). Both are valid; the IDN parser handles both."""
        return self._transport.query("*IDN?")

    def reset(self) -> None:
        """*RST + *CLS — factory-reset, clear errors."""
        self._transport.write("*RST")
        self._transport.write("*CLS")

    def initialize(self) -> None:
        """Apply config and verify clean state."""
        self.reset()
        self._transport.write(f":SENS:VOLT:DC:NPLC {self._config.nplc}")
        # Auto-range applies separately per-function on the 34461A.
        # We set the common ones here so subsequent `measure_*` calls
        # don't need to repeat.
        auto = "ON" if self._config.auto_range else "OFF"
        self._transport.write(f":SENS:VOLT:DC:RANG:AUTO {auto}")
        self._transport.write(f":SENS:CURR:DC:RANG:AUTO {auto}")
        self._transport.write(f":SENS:RES:RANG:AUTO {auto}")
        self._initialized = True
        self._raise_if_error()

    # ------------------------------------------------------------------
    # Measurements
    # ------------------------------------------------------------------

    def measure_voltage_dc(self, range_v: Optional[float] = None) -> float:
        """One-shot DC voltage measurement (volts).

        `range_v` is optional — when omitted, the DMM's auto-range
        picks the right range based on the previous reading. Use the
        explicit range when you know what magnitude to expect (faster,
        less likely to misrange on a noisy line)."""
        return self._meas(":MEAS:VOLT:DC?", range_v)

    def measure_voltage_ac(self, range_v: Optional[float] = None) -> float:
        """One-shot AC voltage measurement (true-RMS, in volts)."""
        return self._meas(":MEAS:VOLT:AC?", range_v)

    def measure_current_dc(self, range_a: Optional[float] = None) -> float:
        """One-shot DC current measurement (amps)."""
        return self._meas(":MEAS:CURR:DC?", range_a)

    def measure_current_ac(self, range_a: Optional[float] = None) -> float:
        """One-shot AC current measurement (true-RMS, in amps)."""
        return self._meas(":MEAS:CURR:AC?", range_a)

    def measure_resistance(self, range_ohm: Optional[float] = None) -> float:
        """One-shot 2-wire resistance measurement (ohms).

        Use `measure_resistance_4w` for low-resistance / Kelvin
        measurements where lead resistance matters (sheet-resistance
        probing, low-Rcontact characterization)."""
        return self._meas(":MEAS:RES?", range_ohm)

    def measure_resistance_4w(self, range_ohm: Optional[float] = None) -> float:
        """One-shot 4-wire (Kelvin) resistance measurement (ohms)."""
        return self._meas(":MEAS:FRES?", range_ohm)

    def measure_frequency(self) -> float:
        """One-shot frequency measurement (Hz). Auto-ranged."""
        return self._meas(":MEAS:FREQ?", None)

    def configure(self, function: MeasureFunction, range_value: Optional[float] = None) -> None:
        """Configure the DMM for a function without taking a reading.

        Used when you want to set up the measurement, possibly tweak
        NPLC/range/aperture settings, and THEN take repeated readings
        with `read()` — faster than `:MEAS:...?` which reconfigures
        each call.
        """
        if not self._initialized:
            raise SCPIError("Agilent34461A not initialized — call .initialize() first")
        if range_value is not None:
            self._transport.write(f":CONF:{function.value} {range_value}")
        else:
            self._transport.write(f":CONF:{function.value}")

    def read(self) -> float:
        """Take a measurement using the currently-configured function.

        Pair with `configure()` for fast repeated reads. The
        `measure_*` methods are convenience wrappers that
        configure-and-read in one shot.
        """
        if not self._initialized:
            raise SCPIError("Agilent34461A not initialized — call .initialize() first")
        return float(self._transport.query(":READ?"))

    # ------------------------------------------------------------------
    # Error handling — same pattern as Keithley2400.system_error
    # ------------------------------------------------------------------

    def system_error(self) -> tuple[int, str]:
        """Pop the next entry from the SYST:ERR queue.

        Real 34461A returns `+0,"No error"` (note the leading `+`)
        on a clean queue. Our parser handles both `+0` and `0`.
        """
        raw = self._transport.query(":SYST:ERR?")
        code_str, _, message_raw = raw.partition(",")
        message = message_raw.strip().strip('"')
        return int(code_str), message

    def _raise_if_error(self) -> None:
        """Raise if the instrument has a queued error."""
        code, message = self.system_error()
        if code != 0:
            raise SCPIError(f"Agilent 34461A error {code}: {message}")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _meas(self, base_query: str, range_value: Optional[float]) -> float:
        """Issue a `:MEAS:...?` query, optionally with an explicit range."""
        if not self._initialized:
            raise SCPIError("Agilent34461A not initialized — call .initialize() first")
        query = base_query if range_value is None else f"{base_query} {range_value}"
        response = self._transport.query(query)
        return float(response)

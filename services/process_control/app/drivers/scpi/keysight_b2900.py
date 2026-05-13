"""Keysight B2900 SMU driver.

The B2900 series is Keysight's modern SourceMeter family — direct
competitor to the Keithley 2400 series, with a different SCPI dialect:

    B2901A — 1-ch, 21V/3A (210V/1.5A pulse), 6.5-digit
    B2902A — 2-ch B2901A
    B2911A — same envelope, screen + standalone use
    B2912A — 2-ch B2911A
    B2961A — low-noise, 200V/3A
    B2962A — 2-ch B2961A

Sharing with the Keithley driver:
  - Same SCPITransport / InMemoryTransport / VisaTransport plumbing.
  - Same lifecycle (instantiate-with-transport → initialize() →
    operations). Same `system_error()` shape.
  - Same MeasurementReading dataclass for return values.

Different SCPI commands:
  - `:SOUR:FUNC:MODE VOLT|CURR`  (Keithley: `:SOUR:FUNC VOLT|CURR`)
  - `:SENS:REM ON|OFF`            (Keithley: `:SYST:RSEN ON|OFF`)
  - `:SENS:FUNC "VOLT","CURR"`    (Keithley: `:SENS:FUNC "VOLT"`)
  - `:MEAS?` returns whatever's in :FORM:ELEM:SENS (default V,I) —
    no `:READ?` equivalent in the same shape.

These overlap enough that the *abstraction* (set source, configure
compliance, enable output, measure) is shared with the Keithley
driver via a common `SourceFunction` / `MeasurementReading` import —
but the wire-level command translation is different, so the driver
class is its own type.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .keithley_2400 import MeasurementReading, SourceFunction
from .transport import SCPIError, SCPITransport


@dataclass(frozen=True)
class KeysightB2900Config:
    """Static configuration of a Keysight B2900 driver instance.

    Mirrors `Keithley2400Config` but with B2900-flavored defaults:
    the B2901A is a 21V / 3A instrument by default (vs 200V / 1A
    for the 2400), so `current_compliance` defaults higher to match
    the family's continuous rating.

    `nplc` and `four_wire` semantics are identical to the Keithley
    driver — the B2900 just speaks them via different SCPI tokens.
    """

    voltage_compliance: float = 21.0
    current_compliance: float = 0.1
    nplc: float = 1.0
    four_wire: bool = False


class KeysightB2900:
    """High-level driver for the Keysight B2900 SMU family.

    Construct with an open `SCPITransport`. Call `initialize()` to
    apply the configuration. Then call any of the operation methods.

    Example
    -------
    >>> from services.process_control.app.drivers.scpi import (
    ...     KeysightB2900, KeysightB2900Simulator, InMemoryTransport
    ... )
    >>> sim = KeysightB2900Simulator(load_resistance=1500.0)
    >>> driver = KeysightB2900(InMemoryTransport(sim))
    >>> driver.initialize()
    >>> driver.identity().startswith("Keysight Technologies,B2901A")
    True
    >>> driver.set_voltage_source(1.0)
    >>> driver.enable_output()
    >>> reading = driver.measure()
    >>> 0.5e-3 < reading.current < 1.5e-3   # 1V / 1500Ω = 0.667 mA
    True
    """

    def __init__(
        self, transport: SCPITransport, config: Optional[KeysightB2900Config] = None
    ) -> None:
        self._transport = transport
        self._config = config or KeysightB2900Config()
        self._initialized = False

    # ------------------------------------------------------------------
    # Identity + lifecycle
    # ------------------------------------------------------------------

    def identity(self) -> str:
        """Return *IDN?. B2900 IDN format:
        `Keysight Technologies,B2901A,MY12345678,1.2.3-1.0.0-2.0`.
        No "MODEL" prefix — model is the second comma-separated field."""
        return self._transport.query("*IDN?")

    def reset(self) -> None:
        """*RST + *CLS — factory-reset, clear error queue."""
        self._transport.write("*RST")
        self._transport.write("*CLS")

    def initialize(self) -> None:
        """Apply config to the instrument.

        After this call:
          - Compliance limits are set per config.
          - NPLC is set on both voltage and current sense (B2900
            tracks them separately; we keep them matched).
          - Remote sense (4-wire) is set per config.
          - Sense functions configured to measure V and I simultaneously.
          - :MEAS? configured to return V,I in that order.
          - Output is OFF (safety default).
        """
        self.reset()
        self._transport.write(f":SENS:VOLT:PROT {self._config.voltage_compliance}")
        self._transport.write(f":SENS:CURR:PROT {self._config.current_compliance}")
        self._transport.write(f":SENS:VOLT:NPLC {self._config.nplc}")
        self._transport.write(f":SENS:CURR:NPLC {self._config.nplc}")
        self._transport.write(f":SENS:REM {'ON' if self._config.four_wire else 'OFF'}")
        # The B2900 measures multiple functions in a single trigger; pin
        # the set to V,I so :MEAS? returns the V,I shape the driver
        # expects to parse.
        self._transport.write(':SENS:FUNC "VOLT","CURR"')
        self._transport.write(":FORM:ELEM:SENS VOLT,CURR")
        self._transport.write(":OUTP OFF")
        self._initialized = True
        self._raise_if_error()

    # ------------------------------------------------------------------
    # Source configuration
    # ------------------------------------------------------------------

    def set_voltage_source(self, volts: float) -> None:
        """Configure the SMU to source voltage. Does NOT enable output.

        Note the `:SOUR:FUNC:MODE VOLT` token — the extra `:MODE` is
        the B2900 dialect, where on a Keithley 2400 it would be
        `:SOUR:FUNC VOLT`. The driver hides this difference."""
        self._transport.write(":SOUR:FUNC:MODE VOLT")
        self._transport.write(f":SOUR:VOLT {volts:.6E}")

    def set_current_source(self, amps: float) -> None:
        """Configure the SMU to source current. Does NOT enable output."""
        self._transport.write(":SOUR:FUNC:MODE CURR")
        self._transport.write(f":SOUR:CURR {amps:.6E}")

    def set_source_function(self, function: SourceFunction) -> None:
        """Set the source function mode without specifying a level."""
        self._transport.write(f":SOUR:FUNC:MODE {function.value}")

    # ------------------------------------------------------------------
    # Output control
    # ------------------------------------------------------------------

    def enable_output(self) -> None:
        self._transport.write(":OUTP ON")

    def disable_output(self) -> None:
        """De-energize the output. Safety: ALWAYS call before
        disconnecting probes from a powered DUT."""
        self._transport.write(":OUTP OFF")

    def output_state(self) -> bool:
        """True if the output relay is energized, False otherwise."""
        return self._transport.query(":OUTP?") == "1"

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def measure(self) -> MeasurementReading:
        """One-shot V+I measurement using :MEAS?.

        Returns the active voltage and current per the configured
        FORM:ELEM:SENS list (initialize() pins this to V,I)."""
        if not self._initialized:
            raise SCPIError("KeysightB2900 not initialized — call .initialize() first")

        response = self._transport.query(":MEAS?")
        parts = response.split(",")
        if len(parts) < 2:
            raise SCPIError(
                f"unexpected :MEAS? response shape (expected V,I[,R] — got {response!r})"
            )
        voltage = float(parts[0])
        current = float(parts[1])
        resistance = float(parts[2]) if len(parts) >= 3 else None
        return MeasurementReading(voltage=voltage, current=current, resistance=resistance)

    # ------------------------------------------------------------------
    # Sweeps — same Python-in-the-loop approach as Keithley2400.
    # The B2900 has built-in LIST sweep capability, but driving it
    # from the host keeps sweep semantics consistent across vendor
    # families and avoids depending on instrument-specific features
    # that may have firmware-dependent quirks.
    # ------------------------------------------------------------------

    def voltage_sweep(
        self,
        start_v: float,
        stop_v: float,
        steps: int,
        settle_delay_s: float = 0.0,
    ) -> List[MeasurementReading]:
        if steps < 2:
            raise ValueError("voltage_sweep needs steps >= 2")

        readings: List[MeasurementReading] = []
        step = (stop_v - start_v) / (steps - 1)

        try:
            self.set_voltage_source(start_v)
            self.enable_output()
            for i in range(steps):
                v = start_v + i * step
                self.set_voltage_source(v)
                if settle_delay_s > 0:
                    import time

                    time.sleep(settle_delay_s)
                readings.append(self.measure())
        finally:
            self.disable_output()

        return readings

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def system_error(self) -> tuple[int, str]:
        """Pop the next entry from :SYST:ERR?. B2900 prefixes the code
        with `+` for non-negative values; the int() parse tolerates that."""
        raw = self._transport.query(":SYST:ERR?")
        code_str, _, message_raw = raw.partition(",")
        message = message_raw.strip().strip('"')
        return int(code_str), message

    def _raise_if_error(self) -> None:
        code, message = self.system_error()
        if code != 0:
            raise SCPIError(f"Keysight B2900 error {code}: {message}")

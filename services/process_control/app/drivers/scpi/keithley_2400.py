"""Keithley 2400 SourceMeter driver.

The 2400 is a 4-quadrant source-and-measure unit (SMU): it can act as
a voltage source while measuring current, a current source while
measuring voltage, or any combination. It's the workhorse of bench
semiconductor I-V characterization and shows up in nearly every lab
that does electrical metrology — Hall measurements, MOSFET I-V
sweeps, solar cell J-V curves, sheet-resistance probing.

This driver exposes a high-level Pythonic API (`set_voltage_source`,
`set_current_source`, `enable_output`, `measure`, ...) on top of the
SCPI 1999 command set. The SCPI strings are kept in one place so the
high-level methods are short and the wire-level surface is auditable
in a single screen.

The driver is transport-agnostic: it talks to whatever `SCPITransport`
you pass at construction. For tests, that's an `InMemoryTransport`
wrapping `Keithley2400Simulator` (see this directory's other modules).
For production hardware, the planned `VisaTransport` wraps a `pyvisa`
Resource pointed at the instrument's TCP/USB/GPIB address — the
driver's high-level methods don't change.

Why this design
---------------
- One driver class per instrument family, parametrized — the 2400,
  2401, 2410, 2420 differ only in voltage/current ranges. Same SCPI.
- Transport injection — testable without hardware, swappable per
  deployment (lab benchtop vs. rack-mounted instrument over Ethernet).
- Dataclasses (`Keithley2400Config`, `MeasurementReading`) for typed
  return values rather than dicts — the alternative is downstream
  code doing `result["voltage"]` and crashing at runtime when the
  driver changes a key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .transport import SCPIError, SCPITransport


class SourceFunction(str, Enum):
    """What kind of source the 2400 is acting as."""

    VOLTAGE = "VOLT"
    CURRENT = "CURR"


class SenseFunction(str, Enum):
    """What the 2400 is measuring."""

    VOLTAGE = "VOLT"
    CURRENT = "CURR"
    RESISTANCE = "RES"


class OutputState(str, Enum):
    """Output relay state."""

    ON = "ON"
    OFF = "OFF"


# ---------------------------------------------------------------------------
# Config + result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Keithley2400Config:
    """Static configuration of a Keithley 2400 driver instance.

    `voltage_compliance` and `current_compliance` are the safety
    limits — when in voltage-source mode the current is clamped to
    `current_compliance` (and vice versa). Values default to the
    instrument's factory-safe maxima for a 1.5 kΩ load.

    `nplc` (Number of Power Line Cycles) sets the integration time
    of the ADC. 1.0 is the factory default (16.7 ms @ 60 Hz); 0.01
    is fast/noisy, 10.0 is slow/quiet. The semi-lab default is 1.0.

    `four_wire` selects 4-wire (Kelvin) sensing when True. Required
    for accurate low-resistance measurements where lead resistance
    matters (sheet-resistance probing, Hall structures); 2-wire is
    fine for most diode/transistor I-V work.
    """

    voltage_compliance: float = 21.0  # volts
    current_compliance: float = 0.105  # amps
    nplc: float = 1.0
    four_wire: bool = False


@dataclass(frozen=True)
class MeasurementReading:
    """A single READ? result from the 2400.

    Voltage and current are always populated. `resistance` is only
    populated when the sense function is RESISTANCE. `timestamp` is
    UTC ISO-8601, attached client-side at read time (the 2400's
    internal clock can't be trusted across reboots).
    """

    voltage: float  # V
    current: float  # A
    resistance: Optional[float] = None  # ohms, or None if not measured
    timestamp: Optional[str] = None  # ISO-8601 UTC

    @property
    def power(self) -> float:
        """Computed: P = V * I. Useful for solar-cell J-V analysis."""
        return self.voltage * self.current


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


class Keithley2400:
    """High-level driver for the Keithley 2400 SourceMeter.

    Construct with an open `SCPITransport`. Call `initialize()` to
    apply the configuration (compliance limits, NPLC, 4-wire mode).
    Then call any of the operation methods.

    Example
    -------
    >>> from services.process_control.app.drivers.scpi import (
    ...     Keithley2400, Keithley2400Simulator, InMemoryTransport
    ... )
    >>> sim = Keithley2400Simulator(load_resistance=1500)
    >>> driver = Keithley2400(InMemoryTransport(sim))
    >>> driver.initialize()
    >>> driver.identity().startswith("KEITHLEY INSTRUMENTS INC.,MODEL 2400")
    True
    >>> driver.set_voltage_source(1.0)
    >>> driver.enable_output()
    >>> reading = driver.measure()
    >>> 0.5e-3 < reading.current < 1.5e-3   # 1V / 1500Ω = 0.667 mA
    True
    """

    def __init__(
        self, transport: SCPITransport, config: Optional[Keithley2400Config] = None
    ) -> None:
        self._transport = transport
        self._config = config or Keithley2400Config()
        self._initialized = False

    # ------------------------------------------------------------------
    # Initialization + identity
    # ------------------------------------------------------------------

    def identity(self) -> str:
        """Return the instrument's *IDN? string.

        Used to verify we're talking to a 2400 (not, say, a 2401 with
        slightly different voltage limits) before applying config.
        Real-world deployment story: log this at connection time so
        the audit trail records what hardware was on the other end.
        """
        return self._transport.query("*IDN?")

    def reset(self) -> None:
        """Issue *RST — factory-reset the instrument. Idempotent."""
        self._transport.write("*RST")
        self._transport.write("*CLS")  # clear error queue

    def initialize(self) -> None:
        """Apply `Keithley2400Config` to the instrument and verify.

        After this call:
          - Compliance limits are set per config.
          - NPLC is set per config.
          - 4-wire mode is set per config.
          - Output is OFF (safety default — driver never leaves the
            output enabled across initializations).
        """
        self.reset()
        self._transport.write(f":SENS:VOLT:PROT {self._config.voltage_compliance}")
        self._transport.write(f":SENS:CURR:PROT {self._config.current_compliance}")
        self._transport.write(f":SENS:VOLT:NPLC {self._config.nplc}")
        self._transport.write(f":SYST:RSEN {'ON' if self._config.four_wire else 'OFF'}")
        self._transport.write(":OUTP OFF")
        self._initialized = True
        # Surface any errors the instrument complained about during
        # initialization. If the queue isn't empty, abort hard —
        # silently shipping past an init error is the worst outcome.
        self._raise_if_error()

    # ------------------------------------------------------------------
    # Source configuration
    # ------------------------------------------------------------------

    def set_voltage_source(self, volts: float) -> None:
        """Configure the instrument to source `volts` volts.

        Does NOT enable the output — call `enable_output()` separately.
        Two-step configure-then-enable is the safety contract;
        configuring while output is on is allowed but the value
        changes are applied at the next measurement cycle, which is
        confusing. Keep the two operations explicit.
        """
        self._transport.write(":SOUR:FUNC VOLT")
        self._transport.write(f":SOUR:VOLT {volts:.6E}")

    def set_current_source(self, amps: float) -> None:
        """Configure the instrument to source `amps` amperes."""
        self._transport.write(":SOUR:FUNC CURR")
        self._transport.write(f":SOUR:CURR {amps:.6E}")

    def set_sense_function(self, function: SenseFunction) -> None:
        """Set what the instrument is measuring (V / I / R)."""
        self._transport.write(f':SENS:FUNC "{function.value}"')

    # ------------------------------------------------------------------
    # Output control
    # ------------------------------------------------------------------

    def enable_output(self) -> None:
        """Energize the output relay."""
        self._transport.write(":OUTP ON")

    def disable_output(self) -> None:
        """De-energize the output relay. Safety: ALWAYS call before
        disconnecting probes from a powered DUT."""
        self._transport.write(":OUTP OFF")

    def output_state(self) -> OutputState:
        return OutputState.ON if self._transport.query(":OUTP?") == "1" else OutputState.OFF

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def measure(self) -> MeasurementReading:
        """One-shot measurement. Returns the active V + I (and R if
        sense function is RESISTANCE).

        Uses :READ? which is the standard one-shot. The instrument
        returns a comma-separated list whose layout depends on the
        configured sense functions; we always parse "V,I" since
        that's the platform's standard config (set by `initialize`).
        """
        if not self._initialized:
            raise SCPIError("Keithley2400 not initialized — call .initialize() first")

        response = self._transport.query(":READ?")
        parts = response.split(",")
        if len(parts) < 2:
            raise SCPIError(
                f"unexpected :READ? response shape (expected V,I[,R] — got {response!r})"
            )
        voltage = float(parts[0])
        current = float(parts[1])
        resistance = float(parts[2]) if len(parts) >= 3 else None
        return MeasurementReading(voltage=voltage, current=current, resistance=resistance)

    # ------------------------------------------------------------------
    # Sweeps (high-level convenience — implemented in driver, not on
    # the instrument, so we can drive sweep semantics consistently
    # across instrument families without depending on the 2400's
    # built-in LIST mode).
    # ------------------------------------------------------------------

    def voltage_sweep(
        self,
        start_v: float,
        stop_v: float,
        steps: int,
        settle_delay_s: float = 0.0,
    ) -> List[MeasurementReading]:
        """Source a voltage sweep and return one reading per step.

        For long sweeps in production, prefer staged sweeps over the
        instrument's built-in LIST mode (faster, less Python-in-the-loop).
        This convenience method is fine up to a few hundred points;
        the lab's "I-V trace" is typically 50–200 points.
        """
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
            # Safety: always de-energize on exit, even on exception.
            self.disable_output()

        return readings

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def system_error(self) -> tuple[int, str]:
        """Pop the next entry from the SYST:ERR queue.

        Real 2400 returns `0,"No error"` when the queue is empty.
        The error queue is FIFO — call repeatedly until you see code 0.
        """
        raw = self._transport.query(":SYST:ERR?")
        # Response is `<code>,"<message>"`. Hand-parse rather than
        # depending on csv module because the message can contain
        # commas and we want to be tolerant.
        code_str, _, message_raw = raw.partition(",")
        message = message_raw.strip().strip('"')
        return int(code_str), message

    def _raise_if_error(self) -> None:
        """If the instrument has a queued error, raise."""
        code, message = self.system_error()
        if code != 0:
            raise SCPIError(f"Keithley 2400 error {code}: {message}")

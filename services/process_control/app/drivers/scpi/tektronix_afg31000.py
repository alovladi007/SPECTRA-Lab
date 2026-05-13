"""Tektronix AFG31000 series Arbitrary Function Generator driver.

The AFG31000 is Tektronix's modern function/arbitrary-waveform
generator family. Third instrument category in the platform's SCPI
stack:

  - Keithley 2400 / Keysight B2900: SourceMeters (4-quadrant source + measure)
  - Agilent 34461A: DMM (measure-only)
  - AFG31000: function generator (source-only, V(t) waveforms)

This driver covers channel 1 of the AFG31000 — sufficient for the
common semiconductor lab use cases: clock stimulus generation,
AC bias for impedance characterization, pulsed I-V drive (in
combination with a SMU), and calibration of measurement equipment.
Channel 2 (on the dual-channel variants) shares the SCPI syntax
with `:SOUR2:...` substituted; a future PR can either parameterize
the driver or expose a sibling class.

What this driver supports
-------------------------
- Waveform shape: sine, square, ramp, pulse, DC, noise, USER
- Frequency: 1 µHz to model-dependent max (25 MHz on AFG31021,
  up to 250 MHz on AFG31252)
- Amplitude with configurable unit (Vpp, Vrms, dBm)
- DC offset
- Phase (deg)
- Square-wave duty cycle (1–99%)
- Output ON/OFF with selectable impedance (50 Ω | high-Z)
- Burst mode: continuous or N-cycle gated output

What's intentionally out of scope (for this PR)
-----------------------------------------------
- Channel 2 routing on dual-channel models — see comment above.
- Arbitrary waveform upload (TRACE:DATA).
- Modulation (AM/FM/PM/FSK/PWM).
- Frequency sweep mode (SOUR:SWE) — different from the SMU's
  voltage sweep; the AFG sweeps frequency, not voltage.
- Multi-channel synchronization (SOUR:PHAS:SYNC).

These are all natural extensions when the platform's stimulus
generation needs grow beyond the basic shape-+-frequency case.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .transport import SCPIError, SCPITransport


class Waveform(str, Enum):
    """Waveform shape the AFG31000 can generate.

    String values match the SCPI tokens directly so the driver can
    pass them through unchanged (no translation layer needed)."""

    SINE = "SIN"
    SQUARE = "SQU"
    RAMP = "RAMP"
    PULSE = "PULS"
    DC = "DC"
    NOISE = "NOIS"
    USER = "USER"  # arbitrary waveform loaded via TRACE (not yet exposed)


class VoltageUnit(str, Enum):
    """Amplitude unit for SOUR:VOLT.

    Vpp is the factory default and what most semi-lab work expects
    (peak-to-peak swing). Vrms is the convention for AC characterization
    when comparing against multimeter readings. dBm is for RF-style
    work into a 50 Ω load."""

    VPP = "VPP"
    VRMS = "VRMS"
    DBM = "DBM"


class OutputImpedance(str, Enum):
    """Output impedance setting.

    `OHMS_50` is the factory default — matched to the 50 Ω load the
    instrument is calibrated against. `HIGH_Z` is for driving high-
    impedance loads where the instrument shouldn't dump current into
    a 50 Ω termination. Picking the wrong setting halves the apparent
    amplitude on the DUT, a common source of "why is my AFG output
    half what I asked for" tickets."""

    OHMS_50 = "50"
    HIGH_Z = "INF"


@dataclass(frozen=True)
class TektronixAFG31000Config:
    """Static configuration applied at initialize() time.

    Differs from the SMU configs (Keithley/Keysight): no compliance
    limits to enforce because the AFG isn't measuring. The relevant
    limits are *maximum frequency* and *maximum amplitude*, which
    are model-dependent (see `tektronix_afg_models.py`).

    `output_impedance` and `voltage_unit` are pinned at init so the
    driver's operation methods can be unit-aware without callers
    needing to repeat the choice on every call.
    """

    output_impedance: OutputImpedance = OutputImpedance.OHMS_50
    voltage_unit: VoltageUnit = VoltageUnit.VPP


class TektronixAFG31000:
    """High-level driver for the Tektronix AFG31000 function generator.

    Construct with an open `SCPITransport`. Call `initialize()` to
    apply the configuration. Then call any of the configure/output
    methods.

    Example
    -------
    >>> from services.process_control.app.drivers.scpi import (
    ...     TektronixAFG31000, TektronixAFG31000Simulator, InMemoryTransport
    ... )
    >>> sim = TektronixAFG31000Simulator()
    >>> driver = TektronixAFG31000(InMemoryTransport(sim))
    >>> driver.initialize()
    >>> driver.identity().startswith("TEKTRONIX,AFG31")
    True
    >>> driver.set_waveform(Waveform.SINE)
    >>> driver.set_frequency(1.0e6)  # 1 MHz
    >>> driver.set_amplitude(2.0)    # 2 Vpp
    >>> driver.enable_output()
    """

    def __init__(
        self,
        transport: SCPITransport,
        config: Optional[TektronixAFG31000Config] = None,
    ) -> None:
        self._transport = transport
        self._config = config or TektronixAFG31000Config()
        self._initialized = False

    # ------------------------------------------------------------------
    # Identity + lifecycle
    # ------------------------------------------------------------------

    def identity(self) -> str:
        """*IDN? response. Real AFG31000 returns:
        `TEKTRONIX,AFG31052,SERIAL,FIRMWARE`."""
        return self._transport.query("*IDN?")

    def reset(self) -> None:
        self._transport.write("*RST")
        self._transport.write("*CLS")

    def initialize(self) -> None:
        """Apply config and verify clean state.

        After this call:
          - Output is OFF (safety default — never leave the output
            energized across initializations).
          - Voltage unit is set per config.
          - Output impedance is set per config.
          - Error queue is clear.
        """
        self.reset()
        self._transport.write(f":OUTP1:IMP {self._config.output_impedance.value}")
        self._transport.write(f":SOUR1:VOLT:UNIT {self._config.voltage_unit.value}")
        self._transport.write(":OUTP1 OFF")
        self._initialized = True
        self._raise_if_error()

    # ------------------------------------------------------------------
    # Waveform configuration
    # ------------------------------------------------------------------

    def set_waveform(self, waveform: Waveform) -> None:
        """Select the waveform shape. Does NOT enable the output."""
        self._require_initialized()
        self._transport.write(f":SOUR1:FUNC {waveform.value}")

    def set_frequency(self, hertz: float) -> None:
        """Set the output frequency in Hz.

        Real instruments enforce a model-dependent maximum; the
        registry validates the configured-instrument case via
        `validate_settings_against_afg_model`. The driver doesn't
        re-validate here — callers should pass values they know fit
        the instrument, and the registry has already done the check
        at connect time."""
        self._require_initialized()
        self._transport.write(f":SOUR1:FREQ {hertz:.6E}")

    def set_amplitude(self, amplitude: float) -> None:
        """Set the output amplitude in the configured unit (Vpp / Vrms /
        dBm). Negative amplitudes are rejected by the real instrument."""
        self._require_initialized()
        if amplitude < 0.0:
            raise ValueError(f"amplitude must be non-negative, got {amplitude}")
        self._transport.write(f":SOUR1:VOLT {amplitude:.6E}")

    def set_offset(self, volts: float) -> None:
        """Set the DC offset in volts (absolute, not relative to amplitude).

        The sum |offset| + amplitude/2 must stay within the instrument's
        output range; we don't enforce this here because the real
        instrument will clamp + queue an error which the driver surfaces
        on the next `system_error()` call."""
        self._require_initialized()
        self._transport.write(f":SOUR1:VOLT:OFFS {volts:.6E}")

    def set_phase(self, degrees: float) -> None:
        """Set the phase in degrees (0..360)."""
        self._require_initialized()
        self._transport.write(f":SOUR1:PHAS {degrees:.6E}")

    def set_duty_cycle(self, percent: float) -> None:
        """Set the duty cycle for square-wave output (1..99 %).

        Only meaningful when the configured waveform is SQUARE — the
        driver doesn't enforce that precondition; passing a duty cycle
        while in SINE mode is harmless on the real instrument."""
        self._require_initialized()
        if not 0.0 <= percent <= 100.0:
            raise ValueError(f"duty_cycle must be in [0, 100], got {percent}")
        self._transport.write(f":SOUR1:FUNC:SQU:DCYC {percent:.6E}")

    # ------------------------------------------------------------------
    # Burst mode — N-cycle gated output
    # ------------------------------------------------------------------

    def enable_burst(self, cycles: int) -> None:
        """Configure burst mode to emit `cycles` cycles per trigger.

        After this call, enabling the output starts a single burst.
        Use `disable_burst()` to return to continuous output."""
        self._require_initialized()
        if cycles < 1:
            raise ValueError(f"cycles must be >= 1, got {cycles}")
        self._transport.write(f":SOUR1:BURST:NCYC {cycles}")
        self._transport.write(":SOUR1:BURST:STAT ON")

    def disable_burst(self) -> None:
        """Return to continuous output (default)."""
        self._require_initialized()
        self._transport.write(":SOUR1:BURST:STAT OFF")

    # ------------------------------------------------------------------
    # Output control
    # ------------------------------------------------------------------

    def enable_output(self) -> None:
        """Energize the output relay."""
        self._require_initialized()
        self._transport.write(":OUTP1 ON")

    def disable_output(self) -> None:
        """De-energize the output. Safety: ALWAYS call before
        disconnecting probes from the DUT."""
        self._require_initialized()
        self._transport.write(":OUTP1 OFF")

    def output_state(self) -> bool:
        """True if the output relay is energized."""
        return self._transport.query(":OUTP1?") == "1"

    # ------------------------------------------------------------------
    # Query helpers — read back what the instrument actually has
    # ------------------------------------------------------------------

    def get_frequency(self) -> float:
        """Read back the current frequency setting (Hz)."""
        return float(self._transport.query(":SOUR1:FREQ?"))

    def get_amplitude(self) -> float:
        """Read back the current amplitude in the configured unit."""
        return float(self._transport.query(":SOUR1:VOLT?"))

    def get_offset(self) -> float:
        """Read back the current DC offset (V)."""
        return float(self._transport.query(":SOUR1:VOLT:OFFS?"))

    def get_waveform(self) -> Waveform:
        """Read back the current waveform shape."""
        token = self._transport.query(":SOUR1:FUNC?").strip().upper()
        try:
            return Waveform(token)
        except ValueError as exc:
            raise SCPIError(f"unrecognized waveform token from instrument: {token!r}") from exc

    # ------------------------------------------------------------------
    # Error handling — same shape as the other SCPI drivers
    # ------------------------------------------------------------------

    def system_error(self) -> tuple[int, str]:
        """Pop the next :SYST:ERR? entry. Tek returns `+0,"No error"`
        on a clean queue (leading `+` like the Agilent / Keysight)."""
        raw = self._transport.query(":SYST:ERR?")
        code_str, _, message_raw = raw.partition(",")
        message = message_raw.strip().strip('"')
        return int(code_str), message

    def _raise_if_error(self) -> None:
        code, message = self.system_error()
        if code != 0:
            raise SCPIError(f"Tektronix AFG31000 error {code}: {message}")

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise SCPIError("TektronixAFG31000 not initialized — call .initialize() first")

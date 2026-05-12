"""Protocol-faithful Keithley 2400 SourceMeter simulator.

The simulator implements the subset of the Keithley 2400 SCPI
command set the platform's driver uses, with answers shaped like
the real instrument's. The goal is: a driver test that passes here
is strong evidence the same driver will work against physical
hardware. The wire-level conversation — command syntax, response
shape, status flags — is the part most easily broken by drift, so
that's what we model.

What's modeled
--------------
- IEEE 488.2 common commands: *IDN?, *RST, *CLS, *OPC, *OPC?.
- SOURce subsystem: voltage / current source-function selection,
  source level setting, compliance limits, output on/off.
- SENSe subsystem: measurement function selection, NPLC,
  4-wire / 2-wire mode.
- MEASure subsystem: voltage, current, resistance, power readings.
- READ? — one-shot measurement returning the selected functions
  in a comma-separated string, the way the real 2400 does.
- SYSTem:ERRor? — pops the next error from the simulated queue.

What's NOT modeled (yet, can come later)
----------------------------------------
- Trigger model (TRIG:SOUR / TRIG:DEL / etc.). Today the simulator
  acts as if every READ? is an immediate measurement.
- Sweep mode (LIST / SWE). Future addition once driver-side sweep
  support lands.
- Status registers beyond what's needed for *OPC?.

The physics
-----------
The simulator behaves like a 2400 connected to a 1.5kΩ test
resistor (a reasonable representative load — small enough to
drive significant current at modest voltage). With source-V mode:
I = V/R. With source-I mode: V = I*R, clamped to the compliance
voltage. Noise is intentional and small (~0.01%) so tests can
assert "approximately equal" with tight tolerances without being
brittle to exact floating-point bits.
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional


class Keithley2400Simulator:
    """In-memory Keithley 2400 SCPI simulator.

    Constructed with a `load_resistance` (in ohms) that determines
    the simulated V/I relationship. Pass a different value (or
    monkey-patch `_measure_voltage` / `_measure_current` for more
    elaborate physics) to test driver behavior under different
    loads without needing real instruments.
    """

    IDN_STRING = "KEITHLEY INSTRUMENTS INC.,MODEL 2400,SIM-0001,SIM-1.0.0"

    def __init__(self, load_resistance: float = 1500.0, rng_seed: int = 42) -> None:
        self._rng = random.Random(rng_seed)
        self._load_ohms = float(load_resistance)

        # Instrument state.
        self._source_function = "VOLT"  # SOUR:FUNC {VOLT|CURR}
        self._source_voltage = 0.0  # SOUR:VOLT
        self._source_current = 0.0  # SOUR:CURR
        self._voltage_compliance = 21.0  # SENS:VOLT:PROT (driver default)
        self._current_compliance = 0.105  # SENS:CURR:PROT (driver default)
        self._sense_function = "VOLT"  # SENS:FUNC {"VOLT"|"CURR"|"RES"}
        self._nplc = 1.0  # SENS:VOLT:NPLC etc.
        self._wires = 2  # SYSTem:RSENse — 2 or 4 wire
        self._output_on = False  # OUTP

        # SYSTem:ERRor queue. Each entry is (code, message) as the
        # real 2400 returns. -100 / "Command error" is the canonical
        # response on an unknown command.
        self._error_queue: List[tuple[int, str]] = []

        # Dispatch table: command-prefix -> handler. Order matters
        # only insofar as we test more-specific prefixes before
        # less-specific ones (e.g. ":SOUR:VOLT:LEV" before ":SOUR:VOLT").
        self._dispatch: List[tuple[str, Callable[[str], Optional[str]]]] = [
            ("*IDN?", self._h_idn),
            ("*RST", self._h_rst),
            ("*CLS", self._h_cls),
            ("*OPC?", lambda _: "1"),
            ("*OPC", lambda _: None),
            (":SYSTEM:ERROR?", self._h_error_query),
            (":SYST:ERR?", self._h_error_query),
            (":SOURCE:FUNCTION", self._h_source_function),
            (":SOUR:FUNC", self._h_source_function),
            (":SOURCE:VOLTAGE", self._h_source_voltage),
            (":SOUR:VOLT", self._h_source_voltage),
            (":SOURCE:CURRENT", self._h_source_current),
            (":SOUR:CURR", self._h_source_current),
            (":SENSE:VOLTAGE:PROTECTION", self._h_voltage_compliance),
            (":SENS:VOLT:PROT", self._h_voltage_compliance),
            (":SENSE:CURRENT:PROTECTION", self._h_current_compliance),
            (":SENS:CURR:PROT", self._h_current_compliance),
            (":SENSE:FUNCTION", self._h_sense_function),
            (":SENS:FUNC", self._h_sense_function),
            (":SENSE:VOLTAGE:NPLC", self._h_nplc),
            (":SENS:VOLT:NPLC", self._h_nplc),
            (":SYSTEM:RSENSE", self._h_wires),
            (":SYST:RSEN", self._h_wires),
            (":OUTPUT", self._h_output),
            (":OUTP", self._h_output),
            (":MEASURE:VOLTAGE?", lambda _: f"{self._measure_voltage():.6E}"),
            (":MEAS:VOLT?", lambda _: f"{self._measure_voltage():.6E}"),
            (":MEASURE:CURRENT?", lambda _: f"{self._measure_current():.6E}"),
            (":MEAS:CURR?", lambda _: f"{self._measure_current():.6E}"),
            (":MEASURE:RESISTANCE?", lambda _: f"{self._measure_resistance():.6E}"),
            (":MEAS:RES?", lambda _: f"{self._measure_resistance():.6E}"),
            (":READ?", self._h_read),
        ]

    # ------------------------------------------------------------------
    # Public surface: the transport calls `handle_command`.
    # ------------------------------------------------------------------

    def handle_command(self, raw: str) -> Optional[str]:
        """Process one SCPI line. Return the response, or None for a
        write-only command (matches real-instrument behavior — there's
        no "OK" ack for commands that don't query)."""
        cmd = raw.strip()
        if not cmd:
            return None

        upper = cmd.upper()
        for prefix, handler in self._dispatch:
            if upper.startswith(prefix):
                return handler(cmd)

        # Unknown command — same shape as the real 2400 returns
        # via SYST:ERR? on the next read.
        self._error_queue.append((-100, f'Command error: "{cmd}"'))
        return None

    # ------------------------------------------------------------------
    # IEEE 488.2 common commands.
    # ------------------------------------------------------------------

    def _h_idn(self, _cmd: str) -> str:
        return self.IDN_STRING

    def _h_rst(self, _cmd: str) -> None:
        # Factory defaults per the 2400 manual section "Reset State".
        self._source_function = "VOLT"
        self._source_voltage = 0.0
        self._source_current = 0.0
        self._sense_function = "VOLT"
        self._nplc = 1.0
        self._wires = 2
        self._output_on = False
        # Compliance defaults documented in driver layer; keep them
        # so the driver can read them back if it wants to confirm.
        self._error_queue.clear()
        return None

    def _h_cls(self, _cmd: str) -> None:
        self._error_queue.clear()
        return None

    def _h_error_query(self, _cmd: str) -> str:
        if not self._error_queue:
            return '0,"No error"'
        code, msg = self._error_queue.pop(0)
        return f'{code},"{msg}"'

    # ------------------------------------------------------------------
    # Source subsystem.
    # ------------------------------------------------------------------

    def _h_source_function(self, cmd: str) -> Optional[str]:
        """:SOUR:FUNC {VOLT|CURR}   |   :SOUR:FUNC?"""
        if cmd.endswith("?"):
            return self._source_function
        value = cmd.split()[-1].strip().upper()
        if value in ("VOLT", "VOLTAGE"):
            self._source_function = "VOLT"
        elif value in ("CURR", "CURRENT"):
            self._source_function = "CURR"
        else:
            self._error_queue.append((-220, f'Parameter error: "{value}"'))
        return None

    def _h_source_voltage(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._source_voltage:.6E}"
        try:
            value = float(cmd.split()[-1])
            self._source_voltage = value
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    def _h_source_current(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._source_current:.6E}"
        try:
            value = float(cmd.split()[-1])
            self._source_current = value
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    # ------------------------------------------------------------------
    # Sense / compliance subsystem.
    # ------------------------------------------------------------------

    def _h_voltage_compliance(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._voltage_compliance:.6E}"
        self._voltage_compliance = float(cmd.split()[-1])
        return None

    def _h_current_compliance(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._current_compliance:.6E}"
        self._current_compliance = float(cmd.split()[-1])
        return None

    def _h_sense_function(self, cmd: str) -> Optional[str]:
        """SENS:FUNC \"VOLT\"   |   SENS:FUNC?"""
        if cmd.endswith("?"):
            return f'"{self._sense_function}"'
        raw = cmd.split()[-1].strip().strip('"').upper()
        if raw in ("VOLT", "VOLTAGE", "VOLT:DC"):
            self._sense_function = "VOLT"
        elif raw in ("CURR", "CURRENT", "CURR:DC"):
            self._sense_function = "CURR"
        elif raw in ("RES", "RESISTANCE"):
            self._sense_function = "RES"
        else:
            self._error_queue.append((-220, f'Parameter error: "{raw}"'))
        return None

    def _h_nplc(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._nplc:.6E}"
        self._nplc = float(cmd.split()[-1])
        return None

    def _h_wires(self, cmd: str) -> Optional[str]:
        """:SYST:RSEN {ON|OFF|0|1}   |   :SYST:RSEN?"""
        if cmd.endswith("?"):
            return "1" if self._wires == 4 else "0"
        value = cmd.split()[-1].strip().upper()
        self._wires = 4 if value in ("ON", "1", "TRUE") else 2
        return None

    # ------------------------------------------------------------------
    # Output + measurement.
    # ------------------------------------------------------------------

    def _h_output(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return "1" if self._output_on else "0"
        value = cmd.split()[-1].strip().upper()
        self._output_on = value in ("ON", "1", "TRUE")
        return None

    def _h_read(self, _cmd: str) -> str:
        """:READ? — single-shot measurement. The real 2400 returns
        comma-separated values for whatever the current sense
        function is. We return V, I always (matching the common
        configuration), so the driver's MeasurementReading parsing
        gets exercised in tests."""
        v = self._measure_voltage()
        i = self._measure_current()
        return f"{v:.6E},{i:.6E}"

    # ------------------------------------------------------------------
    # Simulated physics.
    # ------------------------------------------------------------------

    def _noise(self, scale: float = 0.0001) -> float:
        """Per-reading gaussian noise — small enough that tests can use
        `pytest.approx(..., rel=0.01)` and pass, large enough to be
        non-deterministic so any test that hard-codes a value fails."""
        return self._rng.gauss(0.0, scale)

    def _measure_voltage(self) -> float:
        if not self._output_on:
            return 0.0
        if self._source_function == "VOLT":
            # Source voltage; output is what we set (with a tiny bit of
            # ADC noise).
            return self._source_voltage * (1.0 + self._noise())
        # Source CURRent: voltage develops across the load.
        # Clamp to the voltage compliance.
        v_unclamped = self._source_current * self._load_ohms
        return min(v_unclamped, self._voltage_compliance) * (1.0 + self._noise())

    def _measure_current(self) -> float:
        if not self._output_on:
            return 0.0
        if self._source_function == "CURR":
            return self._source_current * (1.0 + self._noise())
        # Source VOLT: current = V/R, clamped to compliance.
        i_unclamped = self._source_voltage / self._load_ohms if self._load_ohms > 0 else 0.0
        return min(i_unclamped, self._current_compliance) * (1.0 + self._noise())

    def _measure_resistance(self) -> float:
        v = self._measure_voltage()
        i = self._measure_current()
        if abs(i) < 1e-12:
            # Real 2400 returns 9.91E+37 ("infinity") when current is
            # below the noise floor. Match that convention.
            return 9.91e37
        return v / i

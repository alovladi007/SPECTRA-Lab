"""Protocol-faithful Agilent 34461A SCPI simulator.

Sibling to `Keithley2400Simulator` in `simulator.py`, but for the
different SCPI dialect the 34461A speaks. The simulator:

  - Returns a real-instrument-shaped IDN
  - Handles :CONF:* / :SENS:* / :READ? / :MEAS:* commands
  - Maintains a small amount of state (current function, range,
    NPLC, auto-range) so configure-then-read sequences work
  - Returns a simulated reading whose value depends on the configured
    function: a tiny noisy voltage for VOLT:DC, a small noisy current
    for CURR:DC, a known resistance (1.5 kΩ default load) for RES
  - Implements SYST:ERR? with a FIFO error queue that matches real-
    instrument behavior (+0,"No error" when empty; -100 on unknown)

What's NOT modeled:
  - The full trigger model (TRIG:SOUR / TRIG:DEL / SAMP:COUN).
    The driver doesn't use it yet; can be added when needed.
  - Auto-zero, line-frequency tracking, math features.
  - Aperture mode (PERIOD instead of NPLC).

These omissions don't matter for the driver-functionality tests
landed in the same PR. They're the natural seams for future
extensions when a feature in the real driver needs simulator coverage.
"""

from __future__ import annotations

import random
from typing import Callable, List, Optional


class Agilent34461ASimulator:
    """In-memory Agilent 34461A SCPI simulator.

    Constructed with simulated readings: `voltage_offset` and
    `resistance_ohms`. The defaults give a small reference voltage
    and a 1.5 kΩ resistance — typical for "DMM measuring a low-impedance
    test point." Override either when a test needs specific physics.
    """

    IDN_STRING = "Agilent Technologies,34461A,SIM-0001,A.03.02-SIM"

    def __init__(
        self,
        voltage_offset: float = 1.234,  # V on the VOLT:DC reading
        current_offset: float = 0.005,  # A on the CURR:DC reading
        resistance_ohms: float = 1500.0,  # Ω on the RES reading
        rng_seed: int = 42,
    ) -> None:
        self._rng = random.Random(rng_seed)
        self._voltage_offset = voltage_offset
        self._current_offset = current_offset
        self._resistance_ohms = resistance_ohms

        # Instrument state — configurable via SCPI commands.
        self._function = "VOLT:DC"
        self._nplc = 1.0
        self._auto_range_vdc = True
        self._auto_range_cdc = True
        self._auto_range_res = True
        self._range_vdc: Optional[float] = None
        self._range_cdc: Optional[float] = None
        self._range_res: Optional[float] = None
        self._error_queue: List[tuple[int, str]] = []

        # Dispatch table — same structure as the Keithley sim. Longest
        # / most-specific prefixes appear first so e.g. ":MEAS:VOLT:DC?"
        # matches before ":MEAS:VOLT".
        self._dispatch: List[tuple[str, Callable[[str], Optional[str]]]] = [
            ("*IDN?", lambda _: self.IDN_STRING),
            ("*RST", self._h_rst),
            ("*CLS", self._h_cls),
            (":SYST:ERR?", self._h_error_query),
            (":SYSTEM:ERROR?", self._h_error_query),
            # CONFigure — sets function + optional range, no reading.
            (":CONF:VOLT:DC", self._h_conf_vdc),
            (":CONF:CURR:DC", self._h_conf_cdc),
            (":CONF:RES", self._h_conf_res),
            (":CONF:FRES", self._h_conf_res),  # 4-wire shares state with 2-wire
            # SENSe — NPLC + auto-range.
            (":SENS:VOLT:DC:NPLC", self._h_nplc),
            (":SENS:VOLT:DC:RANG:AUTO", self._h_auto_range_vdc),
            (":SENS:CURR:DC:RANG:AUTO", self._h_auto_range_cdc),
            (":SENS:RES:RANG:AUTO", self._h_auto_range_res),
            # MEASure — one-shot: configure + read.
            (":MEAS:VOLT:DC?", self._h_meas_vdc),
            (":MEAS:VOLT:AC?", self._h_meas_vac),
            (":MEAS:CURR:DC?", self._h_meas_cdc),
            (":MEAS:CURR:AC?", self._h_meas_cac),
            (":MEAS:FRES?", self._h_meas_res),
            (":MEAS:RES?", self._h_meas_res),
            (":MEAS:FREQ?", self._h_meas_freq),
            # READ? — re-read using the previously-configured function.
            (":READ?", self._h_read),
        ]

    # ------------------------------------------------------------------
    # Public surface
    # ------------------------------------------------------------------

    def handle_command(self, raw: str) -> Optional[str]:
        cmd = raw.strip()
        if not cmd:
            return None
        upper = cmd.upper()
        for prefix, handler in self._dispatch:
            if upper.startswith(prefix):
                return handler(cmd)
        # Unknown — same error code/shape as real 34461A.
        self._error_queue.append((-100, f'Undefined header: "{cmd}"'))
        return None

    # ------------------------------------------------------------------
    # IEEE 488.2 + error queue
    # ------------------------------------------------------------------

    def _h_rst(self, _cmd: str) -> None:
        self._function = "VOLT:DC"
        self._nplc = 1.0
        self._auto_range_vdc = True
        self._auto_range_cdc = True
        self._auto_range_res = True
        self._range_vdc = None
        self._range_cdc = None
        self._range_res = None
        self._error_queue.clear()
        return None

    def _h_cls(self, _cmd: str) -> None:
        self._error_queue.clear()
        return None

    def _h_error_query(self, _cmd: str) -> str:
        if not self._error_queue:
            # Real 34461A returns "+0" (with sign). Match the format.
            return '+0,"No error"'
        code, msg = self._error_queue.pop(0)
        sign = "+" if code >= 0 else ""
        return f'{sign}{code},"{msg}"'

    # ------------------------------------------------------------------
    # CONFigure — sets function + range
    # ------------------------------------------------------------------

    def _parse_optional_range(self, cmd: str) -> Optional[float]:
        """Tokens after the SCPI header are the range, or omitted for auto."""
        parts = cmd.split(None, 1)  # split on first whitespace
        if len(parts) < 2:
            return None
        try:
            return float(parts[1].split(",")[0])
        except ValueError:
            return None

    def _h_conf_vdc(self, cmd: str) -> None:
        self._function = "VOLT:DC"
        self._range_vdc = self._parse_optional_range(cmd)
        return None

    def _h_conf_cdc(self, cmd: str) -> None:
        self._function = "CURR:DC"
        self._range_cdc = self._parse_optional_range(cmd)
        return None

    def _h_conf_res(self, cmd: str) -> None:
        self._function = "RES"
        self._range_res = self._parse_optional_range(cmd)
        return None

    # ------------------------------------------------------------------
    # SENSe
    # ------------------------------------------------------------------

    def _h_nplc(self, cmd: str) -> None:
        parts = cmd.split()
        if len(parts) >= 2:
            try:
                self._nplc = float(parts[1])
            except ValueError:
                self._error_queue.append((-220, "Data type error"))
        return None

    def _set_auto_flag(self, cmd: str, attr: str) -> None:
        value = cmd.split()[-1].strip().upper()
        setattr(self, attr, value in ("ON", "1", "TRUE"))

    def _h_auto_range_vdc(self, cmd: str) -> None:
        self._set_auto_flag(cmd, "_auto_range_vdc")
        return None

    def _h_auto_range_cdc(self, cmd: str) -> None:
        self._set_auto_flag(cmd, "_auto_range_cdc")
        return None

    def _h_auto_range_res(self, cmd: str) -> None:
        self._set_auto_flag(cmd, "_auto_range_res")
        return None

    # ------------------------------------------------------------------
    # Measurements
    # ------------------------------------------------------------------

    def _noise(self, scale: float = 0.0001) -> float:
        return self._rng.gauss(0.0, scale)

    def _h_meas_vdc(self, cmd: str) -> str:
        self._function = "VOLT:DC"
        # Range argument, if present, is just consumed for parity.
        _ = self._parse_optional_range(cmd)
        return f"{self._voltage_offset * (1 + self._noise()):.6E}"

    def _h_meas_vac(self, cmd: str) -> str:
        self._function = "VOLT:AC"
        _ = self._parse_optional_range(cmd)
        # AC RMS — small noise on a different value to make it distinct.
        return f"{(self._voltage_offset / 2) * (1 + self._noise()):.6E}"

    def _h_meas_cdc(self, cmd: str) -> str:
        self._function = "CURR:DC"
        _ = self._parse_optional_range(cmd)
        return f"{self._current_offset * (1 + self._noise()):.6E}"

    def _h_meas_cac(self, cmd: str) -> str:
        self._function = "CURR:AC"
        _ = self._parse_optional_range(cmd)
        return f"{(self._current_offset / 2) * (1 + self._noise()):.6E}"

    def _h_meas_res(self, cmd: str) -> str:
        self._function = "RES"
        _ = self._parse_optional_range(cmd)
        return f"{self._resistance_ohms * (1 + self._noise()):.6E}"

    def _h_meas_freq(self, _cmd: str) -> str:
        self._function = "FREQ"
        # 60 Hz line frequency + small jitter — realistic default.
        return f"{60.0 * (1 + self._noise()):.6E}"

    def _h_read(self, _cmd: str) -> str:
        """Re-read using the currently-configured function. Returns
        the same shape as `:MEAS:<function>?` would."""
        if self._function == "VOLT:DC":
            return f"{self._voltage_offset * (1 + self._noise()):.6E}"
        if self._function == "VOLT:AC":
            return f"{(self._voltage_offset / 2) * (1 + self._noise()):.6E}"
        if self._function == "CURR:DC":
            return f"{self._current_offset * (1 + self._noise()):.6E}"
        if self._function == "CURR:AC":
            return f"{(self._current_offset / 2) * (1 + self._noise()):.6E}"
        if self._function == "RES":
            return f"{self._resistance_ohms * (1 + self._noise()):.6E}"
        if self._function == "FREQ":
            return f"{60.0 * (1 + self._noise()):.6E}"
        return "0.0E+00"

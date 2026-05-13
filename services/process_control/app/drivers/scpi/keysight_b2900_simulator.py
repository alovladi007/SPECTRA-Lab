"""Protocol-faithful Keysight B2900 SMU simulator.

Sibling to `Keithley2400Simulator` in `simulator.py` and to
`Agilent34461ASimulator` in `agilent_simulator.py`, but for the B2900
family's SCPI dialect — which differs from the Keithley 2400's in
several places that matter for driver tests:

  - IDN is "Keysight Technologies,B2901A,...", NOT
    "KEITHLEY INSTRUMENTS INC.,MODEL 2400,...". No "MODEL" token, the
    model is the second comma-separated field.
  - Source function selection is `:SOUR:FUNC:MODE VOLT` (note the
    extra `MODE` token) instead of `:SOUR:FUNC VOLT`.
  - Remote sense (4-wire) is `:SENS:REM ON`, not `:SYST:RSEN ON`.
  - Sense function selection uses a comma-separated quoted-string list:
    `:SENS:FUNC "VOLT","CURR"` (the B2900 measures multiple functions
    simultaneously by default; the Keithley 2400 picks one).
  - `:MEAS?` returns whatever is in `:FORM:ELEM:SENS` (default: V,I).

What's modeled
--------------
- IEEE 488.2 common commands: *IDN?, *RST, *CLS, *OPC?.
- Single-channel SOURce subsystem (the B2901A is 1-ch; multi-channel
  B2902A/B2912A/B2962A use channel routing via (@1)/(@2). Not modeled
  yet — driver tests don't need it, but the dispatch table is laid
  out to accommodate it later.)
- SENSe subsystem: protection limits, NPLC, remote-sense (4W), function.
- MEASure subsystem: V, I, R, plus the combined `:MEAS?` form.
- SYSTem:ERRor with FIFO error queue matching real B2900 shape:
  `+0,"No error"` when empty, `-100,"Command error: ..."` on unknown.

What's NOT modeled (yet)
------------------------
- Multi-channel routing — see above.
- Pulse mode (the B2900's pulse capability is the marquee feature
  but requires modeling pulse-train timing the driver doesn't use yet).
- LIST sweep mode (driver does sweeps in Python, like Keithley).
- The full STATus subsystem beyond what *OPC? touches.

The physics
-----------
Same load-resistor model as `Keithley2400Simulator` (1.5 kΩ default).
The B2900 has tighter precision (femto-amp resolution) than the 2400,
but the simulator's noise model is on the same order of magnitude —
real-instrument precision differences show up as accuracy of the
floating-point return value, which a simulator can't realistically
exercise without modeling the actual ADC architecture.
"""

from __future__ import annotations

import random
from typing import Callable, List, Optional


class KeysightB2900Simulator:
    """In-memory Keysight B2900 SCPI simulator.

    Defaults to the B2901A IDN; subclasses override `IDN_STRING` to
    advertise other family members (B2902A, B2911A, ...). The dialect
    is the same across the family — only the IDN and the rated
    voltage/current envelopes differ.
    """

    IDN_STRING = "Keysight Technologies,B2901A,SIM-0001,1.0.0-SIM"

    def __init__(self, load_resistance: float = 1500.0, rng_seed: int = 42) -> None:
        self._rng = random.Random(rng_seed)
        self._load_ohms = float(load_resistance)

        # Instrument state.
        self._source_mode = "VOLT"  # SOUR:FUNC:MODE {VOLT|CURR}
        self._source_voltage = 0.0
        self._source_current = 0.0
        self._voltage_compliance = 21.0
        self._current_compliance = 0.1
        # The B2900 measures multiple functions at once; we track the set.
        self._sense_functions = {"VOLT", "CURR"}
        self._nplc_volt = 1.0
        self._nplc_curr = 1.0
        self._remote_sense = False  # SENS:REM (4-wire) ON/OFF
        self._output_on = False
        # :FORM:ELEM:SENS — which fields :MEAS? returns. Order matters.
        self._format_elements = ["VOLT", "CURR"]
        self._error_queue: List[tuple[int, str]] = []

        # Dispatch table. Longer/more-specific prefixes first so e.g.
        # ":SOUR:FUNC:MODE" beats ":SOUR:FUNC" — the former is unique
        # to the B2900 dialect, the latter would be a syntax error
        # on a real B2900 because it expects MODE.
        self._dispatch: List[tuple[str, Callable[[str], Optional[str]]]] = [
            ("*IDN?", lambda _: self.IDN_STRING),
            ("*RST", self._h_rst),
            ("*CLS", self._h_cls),
            ("*OPC?", lambda _: "1"),
            ("*OPC", lambda _: None),
            (":SYST:ERR?", self._h_error_query),
            (":SYSTEM:ERROR?", self._h_error_query),
            # SOURce — note `:MODE` is mandatory on the B2900.
            (":SOUR:FUNC:MODE", self._h_source_mode),
            (":SOURCE:FUNCTION:MODE", self._h_source_mode),
            (":SOUR:VOLT", self._h_source_voltage),
            (":SOURCE:VOLTAGE", self._h_source_voltage),
            (":SOUR:CURR", self._h_source_current),
            (":SOURCE:CURRENT", self._h_source_current),
            # SENSe — compliance limits, NPLC, remote sense, function set.
            (":SENS:VOLT:PROT", self._h_voltage_compliance),
            (":SENS:CURR:PROT", self._h_current_compliance),
            (":SENS:VOLT:NPLC", self._h_nplc_volt),
            (":SENS:CURR:NPLC", self._h_nplc_curr),
            (":SENS:REM", self._h_remote_sense),
            (":SENSE:REMOTE", self._h_remote_sense),
            (":SENS:FUNC", self._h_sense_function),
            (":SENSE:FUNCTION", self._h_sense_function),
            # FORMat — what :MEAS? returns.
            (":FORM:ELEM:SENS", self._h_format_elements),
            (":FORMAT:ELEMENTS:SENSE", self._h_format_elements),
            # OUTPut.
            (":OUTP", self._h_output),
            (":OUTPUT", self._h_output),
            # MEASure.
            (":MEAS:VOLT?", lambda _: f"{self._measure_voltage():.6E}"),
            (":MEASURE:VOLTAGE?", lambda _: f"{self._measure_voltage():.6E}"),
            (":MEAS:CURR?", lambda _: f"{self._measure_current():.6E}"),
            (":MEASURE:CURRENT?", lambda _: f"{self._measure_current():.6E}"),
            (":MEAS:RES?", lambda _: f"{self._measure_resistance():.6E}"),
            (":MEASURE:RESISTANCE?", lambda _: f"{self._measure_resistance():.6E}"),
            (":MEAS?", self._h_meas_combined),
            (":MEASURE?", self._h_meas_combined),
            (":READ?", self._h_meas_combined),
        ]

    # ------------------------------------------------------------------
    # Public surface — transport calls this.
    # ------------------------------------------------------------------

    def handle_command(self, raw: str) -> Optional[str]:
        cmd = raw.strip()
        if not cmd:
            return None
        upper = cmd.upper()
        for prefix, handler in self._dispatch:
            if upper.startswith(prefix):
                return handler(cmd)
        # Unknown — same error shape as real B2900.
        self._error_queue.append((-100, f'Command error: "{cmd}"'))
        return None

    # ------------------------------------------------------------------
    # IEEE 488.2
    # ------------------------------------------------------------------

    def _h_rst(self, _cmd: str) -> None:
        self._source_mode = "VOLT"
        self._source_voltage = 0.0
        self._source_current = 0.0
        self._sense_functions = {"VOLT", "CURR"}
        self._nplc_volt = 1.0
        self._nplc_curr = 1.0
        self._remote_sense = False
        self._output_on = False
        self._format_elements = ["VOLT", "CURR"]
        self._error_queue.clear()
        return None

    def _h_cls(self, _cmd: str) -> None:
        self._error_queue.clear()
        return None

    def _h_error_query(self, _cmd: str) -> str:
        if not self._error_queue:
            # B2900 always prefixes with `+`; match the format.
            return '+0,"No error"'
        code, msg = self._error_queue.pop(0)
        sign = "+" if code >= 0 else ""
        return f'{sign}{code},"{msg}"'

    # ------------------------------------------------------------------
    # SOURce
    # ------------------------------------------------------------------

    def _h_source_mode(self, cmd: str) -> Optional[str]:
        """:SOUR:FUNC:MODE {VOLT|CURR}  |  :SOUR:FUNC:MODE?"""
        if cmd.endswith("?"):
            return self._source_mode
        value = cmd.split()[-1].strip().upper()
        if value in ("VOLT", "VOLTAGE"):
            self._source_mode = "VOLT"
        elif value in ("CURR", "CURRENT"):
            self._source_mode = "CURR"
        else:
            self._error_queue.append((-220, f'Parameter error: "{value}"'))
        return None

    def _h_source_voltage(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._source_voltage:.6E}"
        try:
            self._source_voltage = float(cmd.split()[-1])
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    def _h_source_current(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._source_current:.6E}"
        try:
            self._source_current = float(cmd.split()[-1])
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    # ------------------------------------------------------------------
    # SENSe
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

    def _h_nplc_volt(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._nplc_volt:.6E}"
        self._nplc_volt = float(cmd.split()[-1])
        return None

    def _h_nplc_curr(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._nplc_curr:.6E}"
        self._nplc_curr = float(cmd.split()[-1])
        return None

    def _h_remote_sense(self, cmd: str) -> Optional[str]:
        """:SENS:REM {ON|OFF|0|1}  |  :SENS:REM?"""
        if cmd.endswith("?"):
            return "1" if self._remote_sense else "0"
        value = cmd.split()[-1].strip().upper()
        self._remote_sense = value in ("ON", "1", "TRUE")
        return None

    def _h_sense_function(self, cmd: str) -> Optional[str]:
        """:SENS:FUNC "VOLT","CURR"  |  :SENS:FUNC?

        The B2900 takes a quoted-string list of functions to enable
        simultaneously. We parse the tokens after the command, strip
        quotes, and replace the set.
        """
        if cmd.endswith("?"):
            quoted = ",".join(f'"{f}"' for f in sorted(self._sense_functions))
            return quoted
        # Everything after the first whitespace is the argument list.
        parts = cmd.split(None, 1)
        if len(parts) < 2:
            return None
        funcs = set()
        for token in parts[1].split(","):
            value = token.strip().strip('"').upper()
            if value in ("VOLT", "VOLTAGE", "VOLT:DC"):
                funcs.add("VOLT")
            elif value in ("CURR", "CURRENT", "CURR:DC"):
                funcs.add("CURR")
            elif value in ("RES", "RESISTANCE"):
                funcs.add("RES")
            else:
                self._error_queue.append((-220, f'Parameter error: "{value}"'))
        if funcs:
            self._sense_functions = funcs
        return None

    # ------------------------------------------------------------------
    # FORMat — what :MEAS? returns
    # ------------------------------------------------------------------

    def _h_format_elements(self, cmd: str) -> Optional[str]:
        """:FORM:ELEM:SENS VOLT,CURR  |  :FORM:ELEM:SENS?

        Sets the comma-separated list of fields `:MEAS?` returns.
        Valid tokens: VOLT, CURR, RES, TIME, STAT.
        """
        if cmd.endswith("?"):
            return ",".join(self._format_elements)
        parts = cmd.split(None, 1)
        if len(parts) < 2:
            return None
        elements: List[str] = []
        for token in parts[1].split(","):
            value = token.strip().upper()
            if value in ("VOLT", "CURR", "RES", "TIME", "STAT"):
                elements.append(value)
            else:
                self._error_queue.append((-220, f'Parameter error: "{value}"'))
        if elements:
            self._format_elements = elements
        return None

    # ------------------------------------------------------------------
    # OUTPut
    # ------------------------------------------------------------------

    def _h_output(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return "1" if self._output_on else "0"
        value = cmd.split()[-1].strip().upper()
        self._output_on = value in ("ON", "1", "TRUE")
        return None

    # ------------------------------------------------------------------
    # Measurements
    # ------------------------------------------------------------------

    def _h_meas_combined(self, _cmd: str) -> str:
        """:MEAS? — return whatever's in :FORM:ELEM:SENS, in order.

        Real B2900 returns scientific-notation floats separated by
        commas. We match the format, including the field order
        configured via FORM:ELEM:SENS."""
        out: List[str] = []
        for elem in self._format_elements:
            if elem == "VOLT":
                out.append(f"{self._measure_voltage():.6E}")
            elif elem == "CURR":
                out.append(f"{self._measure_current():.6E}")
            elif elem == "RES":
                out.append(f"{self._measure_resistance():.6E}")
            elif elem == "TIME":
                # Real B2900 stamps the seconds-since-arming; sim returns 0.
                out.append("0.000000E+00")
            elif elem == "STAT":
                out.append("0")
        return ",".join(out)

    # ------------------------------------------------------------------
    # Physics — same load-resistor model as Keithley sim
    # ------------------------------------------------------------------

    def _noise(self, scale: float = 0.0001) -> float:
        return self._rng.gauss(0.0, scale)

    def _measure_voltage(self) -> float:
        if not self._output_on:
            return 0.0
        if self._source_mode == "VOLT":
            return self._source_voltage * (1.0 + self._noise())
        v_unclamped = self._source_current * self._load_ohms
        return min(v_unclamped, self._voltage_compliance) * (1.0 + self._noise())

    def _measure_current(self) -> float:
        if not self._output_on:
            return 0.0
        if self._source_mode == "CURR":
            return self._source_current * (1.0 + self._noise())
        i_unclamped = self._source_voltage / self._load_ohms if self._load_ohms > 0 else 0.0
        return min(i_unclamped, self._current_compliance) * (1.0 + self._noise())

    def _measure_resistance(self) -> float:
        v = self._measure_voltage()
        i = self._measure_current()
        if abs(i) < 1e-12:
            return 9.91e37
        return v / i

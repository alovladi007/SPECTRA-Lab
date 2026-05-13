"""Protocol-faithful Tektronix AFG31000 SCPI simulator.

Third instrument *category* in the SCPI stack, after SourceMeters
(Keithley 2400, Keysight B2900) and DMMs (Agilent 34461A). The
AFG31000 family is a function generator — pure source, no
measurement. It generates V(t) waveforms (sine, square, ramp,
pulse, noise, arbitrary user-defined) at programmable frequency,
amplitude, offset, phase.

What's modeled
--------------
- IEEE 488.2: *IDN?, *RST, *CLS, *OPC?
- SOURce subsystem (channel 1): FUNC, FREQ, VOLT (amplitude),
  VOLT:OFFS (DC offset), VOLT:UNIT (Vpp/Vrms/dBm), PHAS, FUNC:SQU:DCYC
- OUTPut subsystem: OUTP ON/OFF, OUTP:IMP (output impedance)
- BURST subsystem: BURST:STAT, BURST:NCYC
- SYSTem:ERRor with FIFO queue (Tek shape: leading `+`, like Agilent)

What's NOT modeled (yet)
------------------------
- Channel 2 — the multi-channel models (AFG31022, AFG31052, etc.)
  share channel 1's SCPI syntax with `:SOUR2:...` substituted.
  Driver tests don't exercise channel 2 yet.
- Modulation (AM, FM, PM, FSK, PWM).
- Arbitrary waveform upload (:SOUR:FUNC:USER, :TRACE:DATA).
- Sweep mode (:SOUR:SWE).

These omissions don't matter for the driver-functionality tests
landed in the same PR. They're the natural seams for future
extensions once the platform's signal-generator use cases (clock
stimulus, AC characterization, BIST patterns) need them.

The physics
-----------
Nothing to compute — the simulator just remembers what was set and
echoes it back on queries. There's no V/I relationship to model;
the AFG produces a stimulus, not a response. The state-tracking is
what makes configure-then-output sequences testable.
"""

from __future__ import annotations

from typing import Callable, List, Optional


class TektronixAFG31000Simulator:
    """In-memory Tektronix AFG31000 SCPI simulator.

    Defaults to the AFG31052 IDN (mid-range 50 MHz dual-channel).
    Subclasses override `IDN_STRING` to advertise other family members.
    """

    IDN_STRING = "TEKTRONIX,AFG31052,SIM-0001,FIRMWARE-1.0.0-SIM"

    def __init__(self) -> None:
        # Channel-1 state. Defaults match the AFG31000 factory-reset
        # values per the manual (chapter "Default settings").
        self._function = "SIN"  # SIN|SQU|RAMP|PULS|DC|NOIS|USER
        self._frequency_hz = 1000.0
        self._amplitude = 1.0  # in the configured VOLT:UNIT
        self._voltage_unit = "VPP"  # VPP|VRMS|DBM
        self._offset_v = 0.0
        self._phase_deg = 0.0
        self._duty_cycle = 50.0  # only meaningful for SQU
        self._output_on = False
        self._output_impedance = 50.0  # 50 Ω or INF (high-Z)
        # Burst mode (some tests exercise gated/triggered output).
        self._burst_state = False
        self._burst_cycles = 1
        self._error_queue: List[tuple[int, str]] = []

        # Dispatch table — longest/most-specific prefixes first so e.g.
        # ":SOUR1:VOLT:OFFS" matches before ":SOUR1:VOLT".
        self._dispatch: List[tuple[str, Callable[[str], Optional[str]]]] = [
            ("*IDN?", lambda _: self.IDN_STRING),
            ("*RST", self._h_rst),
            ("*CLS", self._h_cls),
            ("*OPC?", lambda _: "1"),
            ("*OPC", lambda _: None),
            (":SYST:ERR?", self._h_error_query),
            (":SYSTEM:ERROR?", self._h_error_query),
            # SOURce — channel 1. Order matters: VOLT:UNIT and VOLT:OFFS
            # before bare VOLT, FUNC:SQU:DCYC before bare FUNC.
            (":SOUR1:VOLT:UNIT", self._h_volt_unit),
            (":SOUR1:VOLT:OFFS", self._h_offset),
            (":SOUR1:VOLTAGE:UNIT", self._h_volt_unit),
            (":SOUR1:VOLTAGE:OFFSET", self._h_offset),
            (":SOUR1:VOLT", self._h_amplitude),
            (":SOUR1:VOLTAGE", self._h_amplitude),
            (":SOUR1:FUNC:SQU:DCYC", self._h_duty_cycle),
            (":SOUR1:FUNCTION:SQUARE:DCYCLE", self._h_duty_cycle),
            (":SOUR1:FUNC", self._h_function),
            (":SOUR1:FUNCTION", self._h_function),
            (":SOUR1:FREQ", self._h_frequency),
            (":SOUR1:FREQUENCY", self._h_frequency),
            (":SOUR1:PHAS", self._h_phase),
            (":SOUR1:PHASE", self._h_phase),
            (":SOUR1:BURST:STAT", self._h_burst_state),
            (":SOUR1:BURST:NCYC", self._h_burst_cycles),
            # OUTPut — OUTP1:IMP must come before bare OUTP1.
            (":OUTP1:IMP", self._h_output_impedance),
            (":OUTPUT1:IMPEDANCE", self._h_output_impedance),
            (":OUTP1", self._h_output),
            (":OUTPUT1", self._h_output),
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
        # Unknown — same error shape as real AFG31000.
        self._error_queue.append((-100, f'Command error: "{cmd}"'))
        return None

    # ------------------------------------------------------------------
    # IEEE 488.2
    # ------------------------------------------------------------------

    def _h_rst(self, _cmd: str) -> None:
        self._function = "SIN"
        self._frequency_hz = 1000.0
        self._amplitude = 1.0
        self._voltage_unit = "VPP"
        self._offset_v = 0.0
        self._phase_deg = 0.0
        self._duty_cycle = 50.0
        self._output_on = False
        self._output_impedance = 50.0
        self._burst_state = False
        self._burst_cycles = 1
        self._error_queue.clear()
        return None

    def _h_cls(self, _cmd: str) -> None:
        self._error_queue.clear()
        return None

    def _h_error_query(self, _cmd: str) -> str:
        if not self._error_queue:
            return '+0,"No error"'
        code, msg = self._error_queue.pop(0)
        sign = "+" if code >= 0 else ""
        return f'{sign}{code},"{msg}"'

    # ------------------------------------------------------------------
    # SOURce
    # ------------------------------------------------------------------

    _VALID_FUNCTIONS = {"SIN", "SQU", "RAMP", "PULS", "DC", "NOIS", "USER"}

    def _h_function(self, cmd: str) -> Optional[str]:
        """:SOUR1:FUNC {SIN|SQU|RAMP|...} | :SOUR1:FUNC?"""
        if cmd.endswith("?"):
            return self._function
        value = cmd.split()[-1].strip().upper()
        # Accept long forms (SINE, SQUARE, ...) as aliases for the short.
        long_to_short = {
            "SINE": "SIN",
            "SQUARE": "SQU",
            "RAMP": "RAMP",
            "PULSE": "PULS",
            "DC": "DC",
            "NOISE": "NOIS",
            "USER": "USER",
        }
        canonical = long_to_short.get(value, value)
        if canonical in self._VALID_FUNCTIONS:
            self._function = canonical
        else:
            self._error_queue.append((-220, f'Parameter error: "{value}"'))
        return None

    def _h_frequency(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._frequency_hz:.6E}"
        try:
            self._frequency_hz = float(cmd.split()[-1])
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    def _h_amplitude(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._amplitude:.6E}"
        try:
            self._amplitude = float(cmd.split()[-1])
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    def _h_offset(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._offset_v:.6E}"
        try:
            self._offset_v = float(cmd.split()[-1])
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    def _h_volt_unit(self, cmd: str) -> Optional[str]:
        """:SOUR1:VOLT:UNIT {VPP|VRMS|DBM} | :SOUR1:VOLT:UNIT?"""
        if cmd.endswith("?"):
            return self._voltage_unit
        value = cmd.split()[-1].strip().upper()
        if value in ("VPP", "VRMS", "DBM"):
            self._voltage_unit = value
        else:
            self._error_queue.append((-220, f'Parameter error: "{value}"'))
        return None

    def _h_phase(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._phase_deg:.6E}"
        try:
            self._phase_deg = float(cmd.split()[-1])
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    def _h_duty_cycle(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._duty_cycle:.6E}"
        try:
            value = float(cmd.split()[-1])
            if 0.0 <= value <= 100.0:
                self._duty_cycle = value
            else:
                self._error_queue.append((-222, "Data out of range"))
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
        return None

    def _h_burst_state(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return "1" if self._burst_state else "0"
        value = cmd.split()[-1].strip().upper()
        self._burst_state = value in ("ON", "1", "TRUE")
        return None

    def _h_burst_cycles(self, cmd: str) -> Optional[str]:
        if cmd.endswith("?"):
            return f"{self._burst_cycles}"
        try:
            self._burst_cycles = int(float(cmd.split()[-1]))
        except ValueError:
            self._error_queue.append((-220, "Parameter error"))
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

    def _h_output_impedance(self, cmd: str) -> Optional[str]:
        """:OUTP1:IMP {<ohms>|INF|MIN|MAX} | :OUTP1:IMP?

        The AFG31000 supports either 50 Ω (default) or INF (high-Z).
        Intermediate values aren't physical but real instruments accept
        them silently — match that.
        """
        if cmd.endswith("?"):
            if self._output_impedance == float("inf"):
                return "9.9E+37"  # AFG convention for infinity
            return f"{self._output_impedance:.6E}"
        value = cmd.split()[-1].strip().upper()
        if value == "INF":
            self._output_impedance = float("inf")
        elif value == "MIN":
            self._output_impedance = 1.0
        elif value == "MAX":
            self._output_impedance = float("inf")
        else:
            try:
                self._output_impedance = float(value)
            except ValueError:
                self._error_queue.append((-220, "Parameter error"))
        return None

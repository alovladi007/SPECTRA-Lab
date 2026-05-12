"""SCPI transport abstraction.

The wire-level details (TCP socket, USB-TMC, GPIB, etc.) are pushed
behind an abstract `SCPITransport` so the driver code stays focused on
the SCPI command set — the part that's worth testing — and the
hardware-specific transport can be swapped per instrument or per
deployment.

The two transports that exist today:

  - `InMemoryTransport` — talks directly to a `Keithley2400Simulator`
    instance in-process. Used by every driver unit test. Zero network,
    deterministic, fast.

  - (planned, not in this PR) `VisaTransport` — wraps a `pyvisa`
    Resource. The driver code is identical; only the transport object
    differs. Adding it is the trivial extension once we have physical
    hardware to point at.

The transport contract is tight on purpose:

    transport.write(command: str) -> None
        Send `command` followed by the terminator. Used for *commands*
        that don't expect a response ("OUTP ON", "*CLS", etc.).

    transport.query(command: str) -> str
        Send `command`, read back the response up to the terminator,
        return the response stripped of trailing whitespace. Used for
        anything that expects a value (":MEAS:VOLT?", "*IDN?", etc.).

The protocol-level terminator is "\n" by default; instruments that
need something else (some Keysight DMMs want "\r\n") configure it
per-transport.
"""

from __future__ import annotations

import abc
from typing import Optional


class SCPIError(Exception):
    """Base class for SCPI-layer errors.

    Raised on protocol violations (unterminated response, unexpected
    null, transport closed, etc.). Hardware-level errors surfaced
    through the SCPI status registers raise subclass exceptions
    defined in driver modules — keeping the protocol layer's
    exception namespace small.
    """


class TransportClosed(SCPIError):
    """Operation attempted on a closed transport."""


class SCPITransport(abc.ABC):
    """Abstract bytes-on-the-wire interface for SCPI instruments.

    Implementations:
      - InMemoryTransport  (this file) — for tests + simulator.
      - VisaTransport      (future)    — for real instruments via pyvisa.

    Sub-classes implement `write` and `query`; the `close` /
    `is_open` hooks are optional and default to no-ops so the
    simplest implementation only has to override the two essential
    methods.
    """

    @abc.abstractmethod
    def write(self, command: str) -> None:
        """Send a SCPI command with no response expected."""

    @abc.abstractmethod
    def query(self, command: str) -> str:
        """Send a SCPI command and return the response (stripped)."""

    def close(self) -> None:  # pragma: no cover - trivial default
        """Release any underlying resources. Idempotent."""

    @property
    def is_open(self) -> bool:  # pragma: no cover - trivial default
        """Whether the transport is currently usable."""
        return True


class InMemoryTransport(SCPITransport):
    """Talks to a `Keithley2400Simulator` (or any SCPI simulator
    implementing `handle_command(text) -> Optional[str]`) directly in
    the same Python process.

    Every test that exercises driver code runs over this transport.
    The simulator is the same shape as a real instrument from the
    driver's point of view — the same commands produce the same
    responses — so a passing test against the simulator is meaningful
    evidence that the wire conversation will work against hardware.
    """

    def __init__(self, simulator) -> None:
        self._sim = simulator
        self._open = True

    def write(self, command: str) -> None:
        if not self._open:
            raise TransportClosed("transport has been closed")
        # Simulator's `handle_command` returns None for write-only commands.
        self._sim.handle_command(command.strip())

    def query(self, command: str) -> str:
        if not self._open:
            raise TransportClosed("transport has been closed")
        response: Optional[str] = self._sim.handle_command(command.strip())
        if response is None:
            # A driver should never `query` a write-only command. Catch
            # the bug here rather than letting `None` leak into parsing
            # logic where it'd produce confusing downstream errors.
            raise SCPIError(
                f"command {command!r} has no response — driver bug: "
                f"used .query() where .write() was expected"
            )
        return response

    def close(self) -> None:
        self._open = False

    @property
    def is_open(self) -> bool:
        return self._open

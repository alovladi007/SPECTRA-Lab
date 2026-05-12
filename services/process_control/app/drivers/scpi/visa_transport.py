"""Production SCPI transport — pyvisa-backed.

The companion to InMemoryTransport (in transport.py) that actually
talks to physical instruments. The split lets every driver test
run hermetically against the simulator while the same driver code
runs unchanged against real hardware in production.

`pyvisa` supports many backends:

  - `pyvisa-py` (pure-Python) covers TCP/IP, USB-TMC, and serial out
    of the box — covers ~all benchtop instruments with an Ethernet
    or USB port.
  - The NI-VISA system backend covers GPIB and exotic interfaces.
  - For our use case (modern benchtop instruments on a lab LAN),
    pyvisa-py is enough and ships without driver installs.

A typical instrument lives at a VISA address like:

    "TCPIP::192.168.1.42::INSTR"       # Keithley 2400 LXI over LAN
    "USB0::0x05E6::0x2400::01234567::INSTR"   # 2400 over USB-TMC
    "GPIB0::24::INSTR"                  # legacy GPIB at primary addr 24

`VisaTransport("TCPIP::192.168.1.42::INSTR")` opens the session at
construction; `close()` releases it. Read/write timeouts are
configurable; defaults are 5 s, which is generous for SCPI commands
but not so long that a hung instrument silently stalls the worker.

Why not pyvisa-py's own context manager
---------------------------------------
We need (a) the SCPITransport interface contract (write / query /
close / is_open) for substitutability with InMemoryTransport, and
(b) the option to wrap the connection in our own retry / circuit-
breaker logic later without touching driver code. A thin adapter
class is the right shape.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .transport import SCPIError, SCPITransport, TransportClosed

logger = logging.getLogger(__name__)

# Default timeouts (milliseconds). 5 seconds is a sane upper bound for
# SCPI commands; bench instruments respond in <1 second for most
# operations. A longer timeout would hide a hung instrument; shorter
# would risk false negatives on legitimately slow operations
# (long-integration measurements, sweeps).
_DEFAULT_TIMEOUT_MS = 5000

# SCPI standard line terminator. Some instruments accept "\r\n" or
# nothing; "\n" works for Keithley 2400 + most modern gear.
_DEFAULT_TERMINATION = "\n"


class VisaTransport(SCPITransport):
    """SCPITransport backed by a pyvisa Resource.

    Pass either a VISA resource string (`address`), or a pre-opened
    pyvisa Resource (`resource`) — the second form is convenient
    when the caller wants control over ResourceManager construction
    (e.g. to point at a specific backend like `"@py"`). Exactly one
    of the two must be provided.

    Constructor opens the session. `close()` releases it. The
    transport is safe to use only between those two — `is_open`
    reflects this.
    """

    def __init__(
        self,
        address: Optional[str] = None,
        *,
        resource: Optional[Any] = None,
        timeout_ms: int = _DEFAULT_TIMEOUT_MS,
        read_termination: str = _DEFAULT_TERMINATION,
        write_termination: str = _DEFAULT_TERMINATION,
        resource_manager: Optional[Any] = None,
    ) -> None:
        if (address is None) == (resource is None):
            raise ValueError("VisaTransport requires exactly one of `address` or `resource`")

        if resource is not None:
            self._resource = resource
            self._owns_resource = False
        else:
            # Lazily import pyvisa so non-hardware paths (unit tests,
            # workers that don't touch instruments) don't pay the import
            # cost. The package is already in requirements.txt for
            # production deployments.
            import pyvisa

            rm = resource_manager or pyvisa.ResourceManager()
            self._resource = rm.open_resource(address)  # type: ignore[union-attr]
            self._owns_resource = True

        # Apply timeouts + terminators on whichever Resource we hold.
        # pyvisa.Resource's interface is consistent across backends.
        self._resource.timeout = timeout_ms
        self._resource.read_termination = read_termination
        self._resource.write_termination = write_termination
        self._open = True

        logger.info(
            "VisaTransport opened: address=%s timeout_ms=%s",
            address or repr(resource),
            timeout_ms,
        )

    # ------------------------------------------------------------------
    # SCPITransport interface
    # ------------------------------------------------------------------

    def write(self, command: str) -> None:
        if not self._open:
            raise TransportClosed("VisaTransport has been closed")
        try:
            self._resource.write(command)
        except Exception as exc:  # pyvisa raises various Errors; surface as SCPIError
            raise SCPIError(f"VISA write failed for {command!r}: {exc}") from exc

    def query(self, command: str) -> str:
        if not self._open:
            raise TransportClosed("VisaTransport has been closed")
        try:
            # pyvisa.Resource.query() does write + read_termination-aware
            # read in one call, which is exactly what we want.
            response = self._resource.query(command)
        except Exception as exc:
            raise SCPIError(f"VISA query failed for {command!r}: {exc}") from exc
        return response.strip()

    def close(self) -> None:
        """Release the VISA session. Idempotent."""
        if not self._open:
            return
        self._open = False
        if self._owns_resource:
            try:
                self._resource.close()
            except Exception:  # noqa: BLE001 — best-effort close on shutdown
                logger.warning("VisaTransport: ignored error during close", exc_info=True)
        logger.info("VisaTransport closed")

    @property
    def is_open(self) -> bool:
        return self._open

    # ------------------------------------------------------------------
    # Convenience: context-manager protocol so callers can `with VisaTransport(...) as t:`
    # ------------------------------------------------------------------

    def __enter__(self) -> "VisaTransport":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

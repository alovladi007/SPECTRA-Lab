"""Tests for VisaTransport — the production pyvisa-backed SCPI transport.

The strategy is to inject a fake `pyvisa.Resource` and assert that
the transport's `write` / `query` calls translate to the expected
Resource method calls. No real hardware required; no pyvisa
ResourceManager process started. These tests verify the *adapter*
contract — the part that's most easily broken by a pyvisa version
bump or a code refactor — without depending on a real instrument
being available.

End-to-end "driver talks to simulator over VisaTransport" is also
exercised below: we feed the driver a VisaTransport that wraps a
fake Resource whose `query`/`write` are themselves backed by our
simulator. The driver code then runs unchanged against a transport
that *looks* like pyvisa.
"""

from __future__ import annotations

import pytest

from services.process_control.app.drivers.scpi import (
    Keithley2400,
    Keithley2400Simulator,
    SCPIError,
    VisaTransport,
)
from services.process_control.app.drivers.scpi.transport import TransportClosed


class FakeVisaResource:
    """A pyvisa.Resource-shaped object backed by an in-process simulator.

    pyvisa's Resource API surface is large; we only need the four
    attributes/methods our transport actually touches: timeout,
    read_termination, write_termination, write(), query(), close().
    """

    def __init__(self, simulator: Keithley2400Simulator) -> None:
        self._sim = simulator
        self.timeout: int = 0
        self.read_termination: str = ""
        self.write_termination: str = ""
        self.closed: bool = False
        # Counts of method invocations — assertable from tests.
        self.write_calls: list[str] = []
        self.query_calls: list[str] = []

    def write(self, command: str) -> None:
        if self.closed:
            raise RuntimeError("Resource closed")
        self.write_calls.append(command)
        self._sim.handle_command(command.strip())

    def query(self, command: str) -> str:
        if self.closed:
            raise RuntimeError("Resource closed")
        self.query_calls.append(command)
        response = self._sim.handle_command(command.strip())
        if response is None:
            raise RuntimeError(f"command {command!r} had no response — driver bug")
        # pyvisa's `query` includes the line terminator; the transport's
        # `query` strips it. Mimic that here so we exercise the strip.
        return response + self.read_termination


# ---------------------------------------------------------------------------
# Construction / config
# ---------------------------------------------------------------------------


def test_requires_address_or_resource():
    """The constructor must reject ambiguous / missing input — neither
    address-nor-resource, or both-at-once, are bugs to catch early."""
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)

    with pytest.raises(ValueError, match="exactly one"):
        VisaTransport()  # type: ignore[call-arg]

    with pytest.raises(ValueError, match="exactly one"):
        VisaTransport(address="TCPIP::1.2.3.4::INSTR", resource=fake)


def test_construction_sets_timeout_and_terminators():
    """Verify the transport pushes its config onto the underlying Resource."""
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)

    VisaTransport(
        resource=fake,
        timeout_ms=12345,
        read_termination="\r\n",
        write_termination="\r",
    )

    assert fake.timeout == 12345
    assert fake.read_termination == "\r\n"
    assert fake.write_termination == "\r"


# ---------------------------------------------------------------------------
# write / query contract
# ---------------------------------------------------------------------------


def test_write_forwards_to_resource():
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)
    transport = VisaTransport(resource=fake)

    transport.write("*RST")
    transport.write(":SOUR:VOLT 1.5")

    assert fake.write_calls == ["*RST", ":SOUR:VOLT 1.5"]


def test_query_forwards_to_resource_and_strips_terminator():
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)
    fake.read_termination = "\n"
    transport = VisaTransport(resource=fake, read_termination="\n")

    response = transport.query("*IDN?")

    assert fake.query_calls == ["*IDN?"]
    # IDN response is the simulator's IDN string; trailing \n stripped by
    # transport.query.
    assert response == Keithley2400Simulator.IDN_STRING


def test_write_raises_after_close():
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)
    transport = VisaTransport(resource=fake)
    transport.close()

    with pytest.raises(TransportClosed):
        transport.write("anything")
    with pytest.raises(TransportClosed):
        transport.query("anything?")


def test_query_wraps_underlying_error_as_scpi_error():
    """If pyvisa raises (timeout, abort, etc.) the transport must
    convert to SCPIError — keeps the driver layer's exception surface
    consistent regardless of which transport's underneath."""
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)
    fake.closed = True  # makes any write/query raise
    transport = VisaTransport(resource=fake)

    with pytest.raises(SCPIError, match="VISA query failed"):
        transport.query("*IDN?")
    with pytest.raises(SCPIError, match="VISA write failed"):
        transport.write("*RST")


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_close_is_idempotent():
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)
    transport = VisaTransport(resource=fake)

    transport.close()
    transport.close()  # second close: no-op
    assert not transport.is_open


def test_close_does_not_close_caller_owned_resource():
    """When the caller passes a pre-opened Resource, the transport
    must NOT close it on its own `close()` — the caller manages
    lifecycle of resources it owns."""
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)
    transport = VisaTransport(resource=fake)

    transport.close()
    # Resource itself stays open — the caller still owns it.
    assert not fake.closed


def test_context_manager_closes_on_exit():
    sim = Keithley2400Simulator()
    fake = FakeVisaResource(sim)

    with VisaTransport(resource=fake) as transport:
        assert transport.is_open
    assert not transport.is_open


# ---------------------------------------------------------------------------
# End-to-end: real driver code running over VisaTransport
# ---------------------------------------------------------------------------


def test_driver_works_over_visa_transport():
    """The whole point of the transport abstraction: identical driver
    code runs over both transports. Spin up the Keithley2400 driver
    against a VisaTransport-wrapping-FakeVisaResource and verify a
    full configure → source → measure flow works."""
    sim = Keithley2400Simulator(load_resistance=1500.0)
    fake = FakeVisaResource(sim)
    transport = VisaTransport(resource=fake)
    driver = Keithley2400(transport)

    driver.initialize()
    assert driver.identity().startswith("KEITHLEY INSTRUMENTS INC.,MODEL 2400")

    driver.set_voltage_source(1.5)
    driver.enable_output()
    reading = driver.measure()

    # 1.5 V across 1.5 kΩ → ~1.0 mA, same as in test_keithley_2400.py.
    assert reading.voltage == pytest.approx(1.5, rel=0.01)
    assert reading.current == pytest.approx(1.0e-3, rel=0.01)

    # Confirm the writes/queries actually flowed through the
    # VisaTransport's underlying Resource — not bypassed.
    assert any("*RST" in c for c in fake.write_calls)
    assert any(":SOUR:VOLT" in c for c in fake.write_calls)
    assert any("*IDN?" in c for c in fake.query_calls)

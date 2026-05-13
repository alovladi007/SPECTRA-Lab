"""Instrument registry — resolves a stable `instrument_id` to a driver.

The HTTP layer (services/process_control/app/routers/instruments.py)
gets a string `instrument_id` from the request path. The registry's
job is to map that to a configured driver instance — either a real
one talking to hardware via `VisaTransport`, or a simulator one for
dev/CI/SIMULATION_MODE deployments.

Today's registry is static config: instruments declared via env
vars, one per instrument. A future iteration will read from the
`instruments` SQLAlchemy table once that's fully under alembic and
the LIMS UI can edit it.

Env-var config schema
---------------------

For each instrument:
    INSTRUMENT_<ID>_KIND=keithley_2400
    INSTRUMENT_<ID>_VISA_ADDRESS=TCPIP::192.168.1.42::INSTR
    (Optional) INSTRUMENT_<ID>_VOLTAGE_COMPLIANCE=21.0
    (Optional) INSTRUMENT_<ID>_CURRENT_COMPLIANCE=0.105
    (Optional) INSTRUMENT_<ID>_FOUR_WIRE=false

So a lab with two SourceMeters would set:

    INSTRUMENT_PROBESTATION1_KIND=keithley_2400
    INSTRUMENT_PROBESTATION1_VISA_ADDRESS=TCPIP::192.168.1.42::INSTR
    INSTRUMENT_BENCH_A_KIND=keithley_2400
    INSTRUMENT_BENCH_A_VISA_ADDRESS=USB0::0x05E6::0x2400::01234567::INSTR

Simulation mode
---------------

When `SIMULATION_MODE=true` (the platform-wide kill switch already
used by `process_control/main.py`), the registry returns simulator-
backed drivers regardless of what `VISA_ADDRESS` says. This is the
correct default for dev, CI, and air-gapped on-prem deployments
without real instruments wired in yet.

The simulator drivers are identical from the HTTP-handler's
point of view — same `Keithley2400` class, same methods. The
only difference is the transport underneath, which is the whole
point of PR #12's architecture.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

from typing import Any

from .drivers.scpi import (
    Agilent34461A,
    Agilent34461AConfig,
    Agilent34461ASimulator,
    InMemoryTransport,
    Keithley2400,
    Keithley2400Config,
    KeysightB2900,
    KeysightB2900Config,
    SCPITransport,
    TektronixAFG31000,
    TektronixAFG31000Config,
    VisaTransport,
)
from .drivers.scpi.keithley_models import (
    KEITHLEY_SMU_MODELS,
    InstrumentModelMismatch,
    get_model_spec,
    parse_model_from_idn,
    validate_compliance_against_model,
    verify_idn_matches_kind,
)
from .drivers.scpi.keysight_b2900_models import (
    KEYSIGHT_B2900_MODELS,
    get_b2900_model_spec,
    parse_keysight_model_from_idn,
    validate_compliance_against_b2900,
    verify_b2900_idn_matches_kind,
)
from .drivers.scpi.keysight_b2900_models import (
    InstrumentModelMismatch as B2900InstrumentModelMismatch,
)
from .drivers.scpi.tektronix_afg_models import (
    TEKTRONIX_AFG_MODELS,
    get_afg_model_spec,
    parse_afg_model_from_idn,
    verify_afg_idn_matches_kind,
)
from .drivers.scpi.tektronix_afg_models import (
    InstrumentModelMismatch as AFGInstrumentModelMismatch,
)

# Cross-vendor kind constants. Today there's one DMM kind; future
# additions (Tektronix-anything, etc.) extend this set.
AGILENT_34461A_KIND = "agilent_34461a"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InstrumentSpec:
    """Static configuration for one instrument."""

    instrument_id: str
    kind: str  # "keithley_2400" (more kinds as more drivers land)
    visa_address: Optional[str]  # None in pure-simulation deployments
    voltage_compliance: float = 21.0
    current_compliance: float = 0.105
    four_wire: bool = False


def _is_simulation_mode() -> bool:
    """Mirrors process_control/main.py:_is_simulation_mode. Re-stated
    here so the registry can be reasoned about in isolation; both
    functions read the same env var with the same semantics."""
    raw = os.getenv("SIMULATION_MODE", "true").strip().lower()
    return raw in ("true", "1", "yes", "on")


def _idn_verification_enabled() -> bool:
    """Whether to verify the on-wire *IDN? matches the configured kind.

    Default ON (safer). Opt out via SCPI_VERIFY_IDN=false for labs
    that intentionally use clone instruments, firmware revisions
    that misreport their model, or hardware-in-the-loop test
    benches that present different IDNs depending on test phase.
    """
    raw = os.getenv("SCPI_VERIFY_IDN", "true").strip().lower()
    return raw in ("true", "1", "yes", "on")


def _discover_specs_from_env() -> List[InstrumentSpec]:
    """Walk os.environ for `INSTRUMENT_<ID>_KIND=...` entries and
    assemble the spec for each unique instrument id."""
    specs: Dict[str, dict] = {}
    for env_key, value in os.environ.items():
        if not env_key.startswith("INSTRUMENT_"):
            continue
        # Strip the INSTRUMENT_ prefix, then partition on the LAST
        # underscore + suffix (KIND, VISA_ADDRESS, etc.). Using rpartition
        # so an instrument id like "BENCH_A" keeps its embedded underscores.
        remainder = env_key[len("INSTRUMENT_") :]
        if "_" not in remainder:
            continue
        # The suffix tokens we recognize — anything else is ignored.
        for suffix in (
            "KIND",
            "VISA_ADDRESS",
            "VOLTAGE_COMPLIANCE",
            "CURRENT_COMPLIANCE",
            "FOUR_WIRE",
        ):
            if remainder.endswith("_" + suffix):
                inst_id = remainder[: -(len(suffix) + 1)]
                specs.setdefault(inst_id, {})[suffix.lower()] = value
                break

    out: List[InstrumentSpec] = []
    for inst_id, fields in specs.items():
        kind = fields.get("kind")
        if not kind:
            logger.warning(
                "Instrument %s has no KIND env var; skipping registration",
                inst_id,
            )
            continue
        out.append(
            InstrumentSpec(
                instrument_id=inst_id,
                kind=kind,
                visa_address=fields.get("visa_address"),
                voltage_compliance=float(fields.get("voltage_compliance", 21.0)),
                current_compliance=float(fields.get("current_compliance", 0.105)),
                four_wire=str(fields.get("four_wire", "false")).strip().lower()
                in ("true", "1", "yes", "on"),
            )
        )
    return out


class InstrumentRegistry:
    """Resolves instrument ids to configured driver factories.

    The registry holds the static `InstrumentSpec` list. A `connect`
    call returns a fresh driver + open transport pair — callers
    `close()` the transport when done (the FastAPI dependency in
    the router uses a try/finally for that).
    """

    def __init__(self, specs: Optional[List[InstrumentSpec]] = None) -> None:
        if specs is None:
            specs = _discover_specs_from_env()
        self._specs: Dict[str, InstrumentSpec] = {s.instrument_id: s for s in specs}

    @classmethod
    def from_env(cls) -> "InstrumentRegistry":
        """Construct from the current process environment."""
        return cls()

    def list_instruments(self) -> List[InstrumentSpec]:
        """All configured specs, sorted by id for deterministic ordering."""
        return sorted(self._specs.values(), key=lambda s: s.instrument_id)

    def __iter__(self) -> Iterator[InstrumentSpec]:
        return iter(self.list_instruments())

    def __contains__(self, instrument_id: str) -> bool:
        return instrument_id in self._specs

    def get_spec(self, instrument_id: str) -> InstrumentSpec:
        if instrument_id not in self._specs:
            raise KeyError(instrument_id)
        return self._specs[instrument_id]

    def connect(self, instrument_id: str) -> tuple[Any, SCPITransport]:
        """Open a driver session for `instrument_id`. Returns the
        initialized driver + its underlying transport so the caller
        can close the transport when done.

        Dispatches on the configured kind:
          - keithley_2400 / 2401 / 2410 / 2420 / 2425 / 2461a → Keithley2400
            family driver (SCPI dialect is identical across the family;
            the simulator class swaps so *IDN? returns the right model).
          - keysight_b2901a / b2902a / b2911a / b2912a / b2961a / b2962a
            → KeysightB2900 driver. Different SCPI dialect from both
            Keithley (no MODEL token, different source-function token,
            different remote-sense command), same SMU abstraction.
          - agilent_34461a → Agilent34461A DMM driver. Different SCPI
            dialect (measure-only), so genuinely a different driver
            class; reuses SCPITransport / InMemoryTransport /
            VisaTransport via the same architecture.
          - tektronix_afg31021 / 31022 / 31051 / 31052 / 31101 / 31102
            / 31151 / 31152 / 31251 / 31252 → TektronixAFG31000 driver.
            Third instrument category — function generator (source-only,
            V(t) waveforms). Different abstraction from both SMU and
            DMM; same underlying transport architecture.

        Raises:
            KeyError: instrument_id is not registered.
            ValueError: kind isn't a known SMU / DMM / AFG, or the
                configured compliance values (SMU-only) exceed the
                model's rated maximum.
            SCPIError: transport open failed (network, auth, etc.).
        """
        spec = self.get_spec(instrument_id)

        # Dispatch on kind. Each branch returns (driver, transport).
        if spec.kind in KEITHLEY_SMU_MODELS:
            return self._connect_keithley_smu(instrument_id, spec)
        if spec.kind in KEYSIGHT_B2900_MODELS:
            return self._connect_keysight_b2900(instrument_id, spec)
        if spec.kind == AGILENT_34461A_KIND:
            return self._connect_agilent_34461a(instrument_id, spec)
        if spec.kind in TEKTRONIX_AFG_MODELS:
            return self._connect_tektronix_afg(instrument_id, spec)

        supported = sorted(
            list(KEITHLEY_SMU_MODELS.keys())
            + list(KEYSIGHT_B2900_MODELS.keys())
            + list(TEKTRONIX_AFG_MODELS.keys())
            + [AGILENT_34461A_KIND]
        )
        raise ValueError(
            f"Instrument {instrument_id} has unsupported kind {spec.kind!r}; "
            f"this build supports: {supported}"
        )

    # ------------------------------------------------------------------
    # Per-family connect helpers
    # ------------------------------------------------------------------

    def _connect_keithley_smu(
        self, instrument_id: str, spec: "InstrumentSpec"
    ) -> tuple[Keithley2400, SCPITransport]:
        """Keithley 2400-family SourceMeter connect path. Validates
        compliance against the model table + does IDN verification
        post-initialize."""

        # Validate compliance values against the model's ceiling *before*
        # any SCPI command flies. A 2400 with voltage_compliance=500.0
        # would have its compliance silently clamped (or rejected) by
        # the real instrument — surfacing it here gives a much clearer
        # error path.
        validate_compliance_against_model(
            spec.kind, spec.voltage_compliance, spec.current_compliance
        )
        model_spec = get_model_spec(spec.kind)

        config = Keithley2400Config(
            voltage_compliance=spec.voltage_compliance,
            current_compliance=spec.current_compliance,
            four_wire=spec.four_wire,
        )

        if _is_simulation_mode() or spec.visa_address is None:
            # Simulator path — picks the right simulator subclass for the
            # configured model so *IDN? returns "MODEL 2410" / "MODEL 2420"
            # / etc. Each connect() gets a fresh simulator; state doesn't
            # bleed between requests.
            sim = model_spec.simulator_class()
            transport: SCPITransport = InMemoryTransport(sim)
            logger.info(
                "InstrumentRegistry: connecting %s (%s) in SIMULATION mode",
                instrument_id,
                model_spec.name,
            )
        else:
            transport = VisaTransport(spec.visa_address)
            logger.info(
                "InstrumentRegistry: connecting %s (%s) to %s",
                instrument_id,
                model_spec.name,
                spec.visa_address,
            )

        driver = Keithley2400(transport, config=config)
        driver.initialize()

        # IDN auto-detection — confirm the instrument on the other end
        # of the wire actually IS the model the config said it would
        # be. Catches the "cable goes to the wrong instrument" mistake
        # before any sweep runs at potentially-dangerous voltages
        # (a 2400's 200V config energizing a 60V-max 2420 would be
        # legitimately bad). Opt-out via SCPI_VERIFY_IDN=false for
        # labs that need to disable it (clone instruments, HIL benches).
        if _idn_verification_enabled():
            try:
                idn = driver.identity()
            except Exception as exc:  # noqa: BLE001 — never fail connect on IDN probe
                logger.warning(
                    "InstrumentRegistry: IDN probe failed for %s: %s — "
                    "continuing without verification",
                    instrument_id,
                    exc,
                )
            else:
                detected = parse_model_from_idn(idn)
                if detected is None:
                    logger.warning(
                        "InstrumentRegistry: could not parse MODEL from IDN "
                        "%r for %s — clone instrument or non-standard firmware?",
                        idn,
                        instrument_id,
                    )
                else:
                    try:
                        verify_idn_matches_kind(spec.kind, idn)
                    except InstrumentModelMismatch:
                        # Tear down the transport before re-raising —
                        # otherwise the caller leaks the open session.
                        transport.close()
                        raise

        return driver, transport

    def _connect_keysight_b2900(
        self, instrument_id: str, spec: "InstrumentSpec"
    ) -> tuple[KeysightB2900, SCPITransport]:
        """Keysight B2900 SMU connect path. Validates compliance against
        the B2900 model table + does IDN verification post-initialize.

        Mirrors `_connect_keithley_smu` but with the B2900-flavored
        parser/validator. Kept as a sibling method (rather than a
        generic SMU helper) because the IDN format and the model-table
        layout differ in shape, not just contents.
        """
        validate_compliance_against_b2900(
            spec.kind, spec.voltage_compliance, spec.current_compliance
        )
        model_spec = get_b2900_model_spec(spec.kind)

        config = KeysightB2900Config(
            voltage_compliance=spec.voltage_compliance,
            current_compliance=spec.current_compliance,
            four_wire=spec.four_wire,
        )

        if _is_simulation_mode() or spec.visa_address is None:
            sim = model_spec.simulator_class()
            transport: SCPITransport = InMemoryTransport(sim)
            logger.info(
                "InstrumentRegistry: connecting %s (%s) in SIMULATION mode",
                instrument_id,
                model_spec.name,
            )
        else:
            transport = VisaTransport(spec.visa_address)
            logger.info(
                "InstrumentRegistry: connecting %s (%s) to %s",
                instrument_id,
                model_spec.name,
                spec.visa_address,
            )

        driver = KeysightB2900(transport, config=config)
        driver.initialize()

        if _idn_verification_enabled():
            try:
                idn = driver.identity()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "InstrumentRegistry: IDN probe failed for %s: %s — "
                    "continuing without verification",
                    instrument_id,
                    exc,
                )
            else:
                detected = parse_keysight_model_from_idn(idn)
                if detected is None:
                    logger.warning(
                        "InstrumentRegistry: could not parse Keysight model "
                        "from IDN %r for %s — clone instrument or non-standard "
                        "firmware?",
                        idn,
                        instrument_id,
                    )
                else:
                    try:
                        verify_b2900_idn_matches_kind(spec.kind, idn)
                    except B2900InstrumentModelMismatch:
                        transport.close()
                        raise

        return driver, transport

    def _connect_tektronix_afg(
        self, instrument_id: str, spec: "InstrumentSpec"
    ) -> tuple[TektronixAFG31000, SCPITransport]:
        """Tektronix AFG31000 function-generator connect path.

        No compliance limits to validate (AFG is source-only; no
        measurement-side limits matter) — the spec's voltage_compliance
        / current_compliance fields are ignored for AFG kinds. Frequency
        / amplitude limits are validated per-call when the driver sets
        them (or upstream, when a future LIMS UI surfaces the model's
        max in the form), not at connect time.

        Does post-initialize IDN verification when SCPI_VERIFY_IDN is
        on, same policy as the SMU / DMM paths.
        """
        model_spec = get_afg_model_spec(spec.kind)

        if _is_simulation_mode() or spec.visa_address is None:
            sim = model_spec.simulator_class()
            transport: SCPITransport = InMemoryTransport(sim)
            logger.info(
                "InstrumentRegistry: connecting %s (%s) in SIMULATION mode",
                instrument_id,
                model_spec.name,
            )
        else:
            transport = VisaTransport(spec.visa_address)
            logger.info(
                "InstrumentRegistry: connecting %s (%s) to %s",
                instrument_id,
                model_spec.name,
                spec.visa_address,
            )

        driver = TektronixAFG31000(transport, config=TektronixAFG31000Config())
        driver.initialize()

        if _idn_verification_enabled():
            try:
                idn = driver.identity()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "InstrumentRegistry: IDN probe failed for %s: %s — "
                    "continuing without verification",
                    instrument_id,
                    exc,
                )
            else:
                detected = parse_afg_model_from_idn(idn)
                if detected is None:
                    logger.warning(
                        "InstrumentRegistry: could not parse Tektronix model "
                        "from IDN %r for %s — clone instrument or non-standard "
                        "firmware?",
                        idn,
                        instrument_id,
                    )
                else:
                    try:
                        verify_afg_idn_matches_kind(spec.kind, idn)
                    except AFGInstrumentModelMismatch:
                        transport.close()
                        raise

        return driver, transport

    def _connect_agilent_34461a(
        self, instrument_id: str, spec: "InstrumentSpec"
    ) -> tuple[Agilent34461A, SCPITransport]:
        """Agilent 34461A DMM connect path. No compliance limits to
        validate (DMM doesn't source); no IDN auto-detection yet
        (the parser knows the Keithley shape, not Agilent's — that's
        a future generalization).
        """
        if _is_simulation_mode() or spec.visa_address is None:
            sim = Agilent34461ASimulator()
            transport: SCPITransport = InMemoryTransport(sim)
            logger.info(
                "InstrumentRegistry: connecting %s (34461A) in SIMULATION mode",
                instrument_id,
            )
        else:
            transport = VisaTransport(spec.visa_address)
            logger.info(
                "InstrumentRegistry: connecting %s (34461A) to %s",
                instrument_id,
                spec.visa_address,
            )

        driver = Agilent34461A(transport, config=Agilent34461AConfig())
        driver.initialize()
        return driver, transport

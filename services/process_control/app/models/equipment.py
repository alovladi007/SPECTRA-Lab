"""SQLAlchemy models for equipment + equipment_events + equipment_alarms.

Mirror the schema created by migration 0013. All three tables are
tenant-scoped under the same `tenant_isolation` Postgres RLS policy
as every other tenant-scoped table.

Why these models live in process_control's models dir
-----------------------------------------------------
Equipment (in the fab-tool sense) is what process_control talks to
via SECS/HSMS. The events + alarms tables are populated by the
EquipmentManager that lives alongside the SCPI registry — both are
"talking to bench/fab hardware" abstractions, so they share a home.
Analytics (yield, trends, etc.) on top of these tables will live in
the analysis service, but the tables themselves belong with the
service that writes them.

Base import — canonical (`services.shared.db.base.Base`) for the same
reason iv_sweep.py and stdf/*.py make that choice: tests' SQLite
fixtures use Base.metadata.create_all, and importing Base via two
paths produces divergent metadata.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)

# Cross-dialect shims: postgresql.UUID/JSONB on PG, String(36)/JSON on
# SQLite — this import alone kept all 437 pc unit tests from running
# (SQLite fixtures could not CREATE TABLE). Phase 4.1.
from services.shared.db.types import JSONBCompat as JSONB, UUIDCompat as UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from services.shared.db.base import Base

_JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")


class Equipment(Base):
    """One registered fab tool the EquipmentManager talks to.

    `name` is the operator-facing slug used in HTTP paths
    (`/equipment/{name}/...`). It must be unique within an org.

    `hsms_role` is "active" (host opens the TCP connection) or
    "passive" (tool opens it; manager listens). Determines whether
    the manager spawns an HsmsConnection.connect() task or an
    HsmsServer accept handler for this row.
    """

    __tablename__ = "equipment"
    __table_args__ = {"extend_existing": True}

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name = Column(String(128), nullable=False)
    kind = Column(String(128), nullable=False)
    hsms_host = Column(String(256), nullable=False)
    hsms_port = Column(Integer, nullable=False)
    hsms_session_id = Column(Integer, nullable=False, default=0)
    hsms_role = Column(String(16), nullable=False, default="active")
    enabled = Column(Boolean, nullable=False, default=True)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    events = relationship(
        "EquipmentEvent",
        back_populates="equipment",
        cascade="all, delete-orphan",
    )
    alarms = relationship(
        "EquipmentAlarm",
        back_populates="equipment",
        cascade="all, delete-orphan",
    )

    def to_payload(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "name": self.name,
            "kind": self.kind,
            "hsms_host": self.hsms_host,
            "hsms_port": self.hsms_port,
            "hsms_session_id": self.hsms_session_id,
            "hsms_role": self.hsms_role,
            "enabled": bool(self.enabled),
            "description": self.description,
            "created_at": (
                self.created_at.isoformat() if isinstance(self.created_at, datetime) else None
            ),
            "updated_at": (
                self.updated_at.isoformat() if isinstance(self.updated_at, datetime) else None
            ),
        }


class EquipmentEvent(Base):
    """One CEID firing received from a fab tool.

    `reports` is the JSON representation of the parsed S6F11 reports
    list — a list of {rptid, values} dicts where `values` is a list
    of typed scalars (int / float / string). The wire-level SecsItem
    types are flattened to JSON-native values; consumers do their
    own type-coercion if they need the original spec types.

    `occurred_at` is host-side receive time. The S6F11 wire format
    doesn't carry the tool's own clock; if the tool needs to report
    its own timestamp, that's a value in one of the reports.
    """

    __tablename__ = "equipment_events"
    __table_args__ = {"extend_existing": True}

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    equipment_id = Column(
        UUID(as_uuid=True),
        ForeignKey("equipment.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataid = Column(BigInteger, nullable=False, default=0)
    ceid = Column(BigInteger, nullable=False)
    reports = Column(_JSON_TYPE, nullable=False, default=list)
    occurred_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    equipment = relationship("Equipment", back_populates="events")

    def to_payload(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "equipment_id": str(self.equipment_id),
            "dataid": int(self.dataid),
            "ceid": int(self.ceid),
            "reports": list(self.reports or []),
            "occurred_at": (
                self.occurred_at.isoformat() if isinstance(self.occurred_at, datetime) else None
            ),
        }


class EquipmentAlarm(Base):
    """One alarm fire from a fab tool.

    Two-row pattern over time:
      - Alarm fires → INSERT with `cleared_at IS NULL`
      - Alarm clears → UPDATE the existing row's `cleared_at = now()`

    Active alarms: `WHERE cleared_at IS NULL`. Historical (acknowledged
    + cleared) alarms have `cleared_at` set.

    The semantics of clear-without-prior-fire (rare; tool resends a
    clear after restart): the EquipmentManager INSERTs a new row with
    `fired_at` and `cleared_at` set to the same time, so the trail is
    consistent even if the original fire was missed.
    """

    __tablename__ = "equipment_alarms"
    __table_args__ = {"extend_existing": True}

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    equipment_id = Column(
        UUID(as_uuid=True),
        ForeignKey("equipment.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    alid = Column(BigInteger, nullable=False)
    alcd = Column(Integer, nullable=False)
    severity = Column(Integer, nullable=False, default=0)
    altx = Column(Text, nullable=False, default="")
    fired_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    cleared_at = Column(DateTime(timezone=True), nullable=True)

    equipment = relationship("Equipment", back_populates="alarms")

    @property
    def is_active(self) -> bool:
        """True if the alarm hasn't been cleared yet."""
        return self.cleared_at is None

    def to_payload(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "equipment_id": str(self.equipment_id),
            "alid": int(self.alid),
            "alcd": int(self.alcd),
            "severity": int(self.severity),
            "altx": self.altx,
            "fired_at": (
                self.fired_at.isoformat() if isinstance(self.fired_at, datetime) else None
            ),
            "cleared_at": (
                self.cleared_at.isoformat() if isinstance(self.cleared_at, datetime) else None
            ),
            "is_active": self.cleared_at is None,
        }

"""SQLAlchemy model for the iv_sweeps table.

Mirrors the schema created by migration 0011. Tenant-scoped under
the same `tenant_isolation` Postgres RLS policy as the other
27 tenant-scoped tables — at the ORM level, queries through a
session that's been pinned to the user's org (via
`services.shared.tenancy.set_session_tenant`, wired by
`services.shared.db.deps.get_current_user`) automatically only
see that org's sweeps.

This file deliberately lives in process_control's models dir
(not the shared models module) because the iv_sweeps surface
is process_control-specific: nothing in analysis or lims reads
or writes it. Keeping the model with its service simplifies
the dependency direction.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text

# Cross-dialect shims: postgresql.UUID/JSONB on PG, String(36)/JSON on
# SQLite — this import alone kept all 437 pc unit tests from running
# (SQLite fixtures could not CREATE TABLE). Phase 4.1.
from services.shared.db.types import JSONBCompat as JSONB, UUIDCompat as UUID
from sqlalchemy.sql import func

# JSONB on Postgres; plain JSON on SQLite (the test fixture's dialect).
# The actual production migration (0011) creates the column as JSONB
# directly; this dialect-variant only matters for `Base.metadata.create_all`
# used in test fixtures.
_JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")

# Import Base via its canonical fully-qualified path so this model
# registers on the SAME metadata everything else (alembic, the
# Base.metadata.create_all used by SQLite test fixtures) uses.
# The other process_control models use a relative sys.path hack
# (`from db.base import Base`); that loads a separate `Base` instance
# and produces a divergent metadata. For iv_sweeps we deliberately
# don't follow that pattern — the tests need the table to be
# discoverable from `services.shared.db.base.Base.metadata`.
from services.shared.db.base import Base


class IVSweep(Base):
    """One persisted I-V sweep result.

    Created at the moment the POST /api/v1/instruments/{id}/iv-sweep
    endpoint completes (success or failure). `readings` holds the
    same list-of-dicts the HTTP response returns, stored as JSONB so
    the API can return it verbatim and the DB can later index/aggregate.
    """

    __tablename__ = "iv_sweeps"
    __table_args__ = {"extend_existing": True}

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    instrument_id = Column(String(128), nullable=False)
    status = Column(String(32), nullable=False)  # "completed" | "failed"
    start_v = Column(Float, nullable=False)
    stop_v = Column(Float, nullable=False)
    steps = Column(Integer, nullable=False)
    settle_delay_s = Column(Float, nullable=False, default=0.0)
    readings = Column(_JSON_TYPE, nullable=False, default=list)
    error_message = Column(Text, nullable=True)
    duration_ms = Column(Float, nullable=True)
    started_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    def to_payload(self) -> Dict[str, Any]:
        """Render to the API response shape used by the iv_sweep endpoints."""
        return {
            "id": str(self.id),
            "instrument_id": self.instrument_id,
            "status": self.status,
            "start_v": self.start_v,
            "stop_v": self.stop_v,
            "steps": self.steps,
            "settle_delay_s": self.settle_delay_s,
            "readings": list(self.readings or []),
            "error_message": self.error_message,
            "duration_ms": self.duration_ms,
            "started_at": (
                self.started_at.isoformat() if isinstance(self.started_at, datetime) else None
            ),
            "completed_at": (
                self.completed_at.isoformat() if isinstance(self.completed_at, datetime) else None
            ),
        }

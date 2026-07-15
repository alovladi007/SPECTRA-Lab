"""SQLAlchemy models for the stdf_imports + stdf_parametric_summaries tables.

Mirror the schema created by migration 0012. Both tables are
tenant-scoped under the same `tenant_isolation` Postgres RLS policy
as every other tenant-scoped table — at the ORM level, queries
through a session pinned to the user's org automatically see only
that org's imports.

Why this file lives in services/analysis/app/models/
----------------------------------------------------
The STDF upload endpoint is owned by the analysis service. Nothing
in process_control or lims reads or writes these tables today.
Keeping the model with its service simplifies the dependency
direction; if a future cross-service consumer needs the shape, it
can be promoted to services/shared/db/models/.

Base import
-----------
Use the canonical `services.shared.db.base.Base` (not the analysis-
local `db.base` sys.path-hack equivalent). The analysis service has
that hack in some legacy modules, but importing Base via two paths
loads two distinct metadata instances, which breaks `create_all` in
test fixtures. iv_sweep.py made the same choice for the same reason.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
)

# Cross-dialect shims (Phase 4.1): PG UUID/JSONB natively, String(36)/
# JSON on SQLite so test fixtures can create the full shared metadata.
from services.shared.db.types import JSONBCompat as JSONB, UUIDCompat as UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from services.shared.db.base import Base

# JSONB on Postgres; plain JSON on SQLite (test fixtures). The production
# migration creates JSONB columns directly; this variant only matters for
# Base.metadata.create_all in tests.
_JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")


class STDFImport(Base):
    """One persisted STDF upload.

    Created when POST /api/v1/stdf/imports completes successfully.
    Holds file-level provenance (filename, lot_id, ...), yield
    aggregates (total_dut / passed / failed / yield_pct / bin_counts),
    wafer geometry, and the wafer map as JSONB.

    Parametric summaries (per test_num) live in the sibling
    `STDFParametricSummary` table, joined via `stdf_import_id`.
    """

    __tablename__ = "stdf_imports"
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
    filename = Column(String(512), nullable=False)
    size_bytes = Column(BigInteger, nullable=False)
    parse_duration_ms = Column(Float, nullable=False)
    # Provenance from MIR.
    lot_id = Column(String(128), nullable=True, index=True)
    part_typ = Column(String(128), nullable=True)
    tstr_typ = Column(String(128), nullable=True)
    # Yield aggregates.
    total_dut = Column(Integer, nullable=False, default=0)
    passed = Column(Integer, nullable=False, default=0)
    failed = Column(Integer, nullable=False, default=0)
    yield_pct = Column(Float, nullable=False, default=0.0)
    bin_counts = Column(_JSON_TYPE, nullable=False, default=dict)
    # Wafer geometry.
    x_min = Column(Integer, nullable=True)
    x_max = Column(Integer, nullable=True)
    y_min = Column(Integer, nullable=True)
    y_max = Column(Integer, nullable=True)
    wafer_map_json = Column(_JSON_TYPE, nullable=True)
    # Diagnostics.
    unknown_record_count = Column(Integer, nullable=False, default=0)
    warnings = Column(_JSON_TYPE, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    # SQLAlchemy back-ref so consumers can do `import.parametric_summaries`.
    parametric_summaries = relationship(
        "STDFParametricSummary",
        back_populates="stdf_import",
        cascade="all, delete-orphan",
        order_by="STDFParametricSummary.test_num",
    )

    def to_summary_payload(self) -> Dict[str, Any]:
        """Render to the lightweight shape used by GET /imports (list view).

        Excludes the parametric summaries + wafer map — the list view
        is for "show me my recent imports" pagination; details come
        from GET /imports/{id}.
        """
        return {
            "id": str(self.id),
            "filename": self.filename,
            "size_bytes": int(self.size_bytes),
            "lot_id": self.lot_id,
            "part_typ": self.part_typ,
            "tstr_typ": self.tstr_typ,
            "total_dut": self.total_dut,
            "passed": self.passed,
            "failed": self.failed,
            "yield_pct": self.yield_pct,
            "unknown_record_count": self.unknown_record_count,
            "created_at": (
                self.created_at.isoformat() if isinstance(self.created_at, datetime) else None
            ),
        }


class STDFParametricSummary(Base):
    """One parametric-test summary row.

    Created in batches at upload time — one row per unique `test_num`
    encountered in the STDF. The relationship to `STDFImport` is
    1:N via `stdf_import_id`.

    `organization_id` is denormalized from the parent import so the
    RLS predicate can be evaluated on this table without a join.
    """

    __tablename__ = "stdf_parametric_summaries"
    __table_args__ = {"extend_existing": True}

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id = Column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    stdf_import_id = Column(
        UUID(as_uuid=True),
        ForeignKey("stdf_imports.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    test_num = Column(Integer, nullable=False)
    test_txt = Column(String(256), nullable=False, default="")
    units = Column(String(32), nullable=False, default="")
    count = Column(Integer, nullable=False, default=0)
    invalid = Column(Integer, nullable=False, default=0)
    mean = Column(Float, nullable=False, default=0.0)
    std = Column(Float, nullable=False, default=0.0)
    min = Column(Float, nullable=False, default=0.0)
    max = Column(Float, nullable=False, default=0.0)
    p1 = Column(Float, nullable=False, default=0.0)
    p50 = Column(Float, nullable=False, default=0.0)
    p99 = Column(Float, nullable=False, default=0.0)
    lo_limit = Column(Float, nullable=True)
    hi_limit = Column(Float, nullable=True)
    cpk = Column(Float, nullable=True)
    out_of_limits = Column(Integer, nullable=False, default=0)

    stdf_import = relationship("STDFImport", back_populates="parametric_summaries")

    def to_payload(self) -> Dict[str, Any]:
        return {
            "test_num": self.test_num,
            "test_txt": self.test_txt,
            "units": self.units,
            "count": self.count,
            "invalid": self.invalid,
            "mean": self.mean,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "p1": self.p1,
            "p50": self.p50,
            "p99": self.p99,
            "lo_limit": self.lo_limit,
            "hi_limit": self.hi_limit,
            "cpk": self.cpk,
            "out_of_limits": self.out_of_limits,
        }


def stdf_import_to_full_payload(imp: STDFImport) -> Dict[str, Any]:
    """Render to the full shape returned by GET /imports/{id}.

    Includes parametric_summaries + wafer_map. The wafer_map_json
    is stored as the same list-of-dicts shape the upload response
    uses; we return it verbatim plus the extent box on the side.
    """
    wafer_map: Optional[Dict[str, Any]] = None
    if imp.wafer_map_json:
        wafer_map = {
            "extent": [imp.x_min, imp.x_max, imp.y_min, imp.y_max],
            "entry_count": len(imp.wafer_map_json),
            "entries": list(imp.wafer_map_json),
        }
    parametric: List[Dict[str, Any]] = [s.to_payload() for s in imp.parametric_summaries]
    return {
        "id": str(imp.id),
        "filename": imp.filename,
        "size_bytes": int(imp.size_bytes),
        "parse_duration_ms": imp.parse_duration_ms,
        "yield_summary": {
            "total_dut": imp.total_dut,
            "passed": imp.passed,
            "failed": imp.failed,
            "yield_pct": imp.yield_pct,
            "bin_counts": dict(imp.bin_counts or {}),
            "lot_id": imp.lot_id,
            "part_typ": imp.part_typ,
            "tstr_typ": imp.tstr_typ,
            "x_range": (
                [imp.x_min, imp.x_max] if imp.x_min is not None and imp.x_max is not None else None
            ),
            "y_range": (
                [imp.y_min, imp.y_max] if imp.y_min is not None and imp.y_max is not None else None
            ),
        },
        "parametric_summaries": parametric,
        "wafer_map": wafer_map,
        "unknown_record_count": imp.unknown_record_count,
        "warnings": list(imp.warnings or []),
        "created_at": (
            imp.created_at.isoformat() if isinstance(imp.created_at, datetime) else None
        ),
    }

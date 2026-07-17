"""
LIMS API - Global cross-entity search (Phase 6.1).

Backs the header ⌘K command palette: one endpoint that ILIKE-searches the
org's samples, ELN entries, SOPs, equipment, module recipes (cvd / pvd /
cmp / diffusion / oxidation) and CVD runs, returning typed results with a
frontend route for each.

Scoping: every query runs through ``get_tenant_db`` — the session carries
the caller's org GUC, so the tenant_isolation RLS policies (verified
present on all searched tables) do the org filtering in Postgres. Raw SQL
here is deliberate: half the targets are other services' tables (pc
equipment, analysis module recipes) whose ORM models don't belong in this
service, and RLS makes the raw form exactly as safe as the ORM one.
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from services.shared.db.deps import get_current_user, get_tenant_db
from services.shared.db.models import User

router = APIRouter(prefix="/api/search", tags=["search"])

# Modules whose {module}_recipes tables are searched; each maps to its
# manufacturing hub page.
_RECIPE_MODULES = ("cvd", "pvd", "cmp", "diffusion", "oxidation")


class SearchResult(BaseModel):
    type: str  # sample | eln | sop | equipment | recipe | run
    id: str
    title: str
    subtitle: Optional[str] = None
    url: str


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total: int


def _rows(db: Session, sql: str, **params) -> list:
    return db.execute(text(sql), params).fetchall()


@router.get("", response_model=SearchResponse)
@router.get("/", response_model=SearchResponse, include_in_schema=False)
def global_search(
    q: str = Query(..., min_length=2, max_length=200, description="Search text"),
    limit_per_type: int = Query(5, ge=1, le=25),
    db: Session = Depends(get_tenant_db),
    current_user: User = Depends(get_current_user),
) -> SearchResponse:
    """Search the caller's org across all major entities."""
    pattern = f"%{q}%"
    results: List[SearchResult] = []

    for r in _rows(
        db,
        """
        SELECT id, name, lot_code, barcode FROM samples
        WHERE is_deleted = false
          AND (name ILIKE :p OR lot_code ILIKE :p OR barcode ILIKE :p)
        ORDER BY updated_at DESC LIMIT :n
        """,
        p=pattern,
        n=limit_per_type,
    ):
        sub = " · ".join(x for x in (r.lot_code, r.barcode) if x) or None
        results.append(
            SearchResult(
                type="sample",
                id=str(r.id),
                title=r.name,
                subtitle=sub,
                url="/dashboard/lims/samples",
            )
        )

    for r in _rows(
        db,
        """
        SELECT id, title, signed FROM eln_entries
        WHERE title ILIKE :p ORDER BY updated_at DESC LIMIT :n
        """,
        p=pattern,
        n=limit_per_type,
    ):
        results.append(
            SearchResult(
                type="eln",
                id=str(r.id),
                title=r.title,
                subtitle="signed" if r.signed else "draft",
                url="/dashboard/lims/eln",
            )
        )

    for r in _rows(
        db,
        """
        SELECT id, number, title FROM sops
        WHERE retired_at IS NULL AND (number ILIKE :p OR title ILIKE :p)
        ORDER BY updated_at DESC LIMIT :n
        """,
        p=pattern,
        n=limit_per_type,
    ):
        results.append(
            SearchResult(
                type="sop",
                id=str(r.id),
                title=f"{r.number} — {r.title}",
                subtitle=None,
                url="/dashboard/lims/sops",
            )
        )

    for r in _rows(
        db,
        """
        SELECT id, name, kind, description FROM equipment
        WHERE name ILIKE :p OR description ILIKE :p
        ORDER BY updated_at DESC LIMIT :n
        """,
        p=pattern,
        n=limit_per_type,
    ):
        results.append(
            SearchResult(
                type="equipment",
                id=str(r.id),
                title=r.name,
                subtitle=r.kind,
                url=f"/dashboard/equipment/{r.id}",
            )
        )

    # Module recipes: one UNION ALL over the five {module}_recipes tables so
    # LIMIT applies to the merged set, newest first.
    # id::text — the module tables mix uuid and integer PKs, which a bare
    # UNION can't reconcile.
    union = " UNION ALL ".join(
        f"SELECT id::text AS id, name, '{m}' AS module, created_at FROM {m}_recipes WHERE name ILIKE :p"
        for m in _RECIPE_MODULES
    )
    for r in _rows(
        db,
        f"SELECT * FROM ({union}) u ORDER BY created_at DESC LIMIT :n",
        p=pattern,
        n=limit_per_type,
    ):
        results.append(
            SearchResult(
                type="recipe",
                id=str(r.id),
                title=r.name,
                subtitle=f"{r.module} recipe",
                url=f"/dashboard/manufacturing/{r.module}",
            )
        )

    # Runs: cvd_runs is the only module runs table with a human-readable
    # identifier (run_number); the others key on tool/status only.
    for r in _rows(
        db,
        """
        SELECT id, run_number, status FROM cvd_runs
        WHERE run_number ILIKE :p ORDER BY created_at DESC LIMIT :n
        """,
        p=pattern,
        n=limit_per_type,
    ):
        results.append(
            SearchResult(
                type="run",
                id=str(r.id),
                title=r.run_number,
                subtitle=f"CVD run · {r.status}",
                url="/dashboard/manufacturing/cvd",
            )
        )

    return SearchResponse(query=q, results=results, total=len(results))

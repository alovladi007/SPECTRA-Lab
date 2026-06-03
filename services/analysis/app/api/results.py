"""
Analysis API - Results endpoints.

Read-only access to analysis Results (services/shared/db/models.py:Result), which
are produced by runs but previously had NO generic REST surface — only per-domain
result routes (diffusion, ML jobs) existed, so the cross-cutting /results view had
nothing real to read. This exposes the shared Result rows, org-scoped, so the
frontend /results page can list genuine data instead of Math.random mocks.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel, UUID4
from datetime import datetime
import sys
from pathlib import Path

# Add services/shared to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "shared"))

from db.deps import get_db, get_current_user
from db.models import Result, User

router = APIRouter(prefix="/api/v1/results", tags=["results"])


# ============================================================================
# Pydantic Schemas
# ============================================================================


class ResultResponse(BaseModel):
    id: UUID4
    organization_id: UUID4
    run_id: UUID4
    result_type: str
    metrics: dict
    arrays_uri: Optional[str]
    images_uri: Optional[str]
    artifacts_uri: Optional[str]
    report_uri: Optional[str]
    created_at: datetime
    updated_at: Optional[datetime]

    class Config:
        from_attributes = True


# ============================================================================
# Endpoints
# ============================================================================


@router.get("/", response_model=List[ResultResponse])
def list_results(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    run_id: Optional[UUID4] = None,
    result_type: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    List analysis results.

    **Auto-scoped to the caller's organization.**
    """
    query = db.query(Result).filter(Result.organization_id == current_user.organization_id)

    if run_id:
        query = query.filter(Result.run_id == run_id)
    if result_type:
        query = query.filter(Result.result_type == result_type)

    return query.order_by(Result.created_at.desc()).offset(skip).limit(limit).all()


@router.get("/{result_id}", response_model=ResultResponse)
def get_result(
    result_id: UUID4,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Get a single result by ID (org-scoped: cross-org IDs 404)."""
    result = (
        db.query(Result)
        .filter(Result.id == result_id, Result.organization_id == current_user.organization_id)
        .first()
    )

    if not result:
        raise HTTPException(status_code=404, detail="Result not found")

    return result

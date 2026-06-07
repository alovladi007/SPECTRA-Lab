"""E-signature ledger endpoint — list the 21 CFR Part 11 signatures applied to
ELN entries in the caller's organization.

Read-only, org-scoped. Signatures are *created* by POST /api/eln/{id}/sign; this
exposes the ledger for the E-Signatures page (previously mock).
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel, UUID4
from datetime import datetime

from services.shared.db.deps import get_db, get_current_user
from services.shared.db.models import Signature, User

router = APIRouter(prefix="/api/signatures", tags=["signatures"])


class SignatureListItem(BaseModel):
    id: UUID4
    organization_id: UUID4
    entry_id: UUID4
    entry_title: Optional[str]
    signer_id: UUID4
    signer_name: Optional[str]
    method: str
    signature_blob_uri: Optional[str]
    signed_at: datetime


@router.get("/", response_model=List[SignatureListItem])
def list_signatures(
    skip: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List e-signatures in the caller's organization (most-recent first), with
    the signer's name and the signed entry's title joined in."""
    rows = (
        db.query(Signature)
        .filter(Signature.organization_id == current_user.organization_id)
        .order_by(Signature.signed_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return [
        SignatureListItem(
            id=s.id,
            organization_id=s.organization_id,
            entry_id=s.entry_id,
            entry_title=(s.entry.title if s.entry else None),
            signer_id=s.signer_id,
            signer_name=(s.signer.name if s.signer else None),
            method=s.method,
            signature_blob_uri=s.signature_blob_uri,
            signed_at=s.signed_at,
        )
        for s in rows
    ]

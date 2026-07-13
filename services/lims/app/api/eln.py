"""
LIMS API - ELN (Electronic Lab Notebook) endpoints.

Schema reconciliation note (Session 2.1c, 2026-05-02):

    The earlier router used separate `tags`, `linked_runs`, and
    `linked_samples` fields plus an `is_signed` boolean. The actual
    ELNEntry model collapses linked-thing references into a single
    `linked_entities` JSON column and uses `signed`/`signed_at` for
    signature state.

    Likewise, the Signature model has `method` (string: "password",
    "pkcs11", etc.) plus `signature_blob_uri`, not a `signature_hash` +
    `content_hash` pair.

    seed_demo.py writes the model schema (linked_entities={"runs": [...]},
    signed=True). This router now matches.

    The router accepts a flat structure on input that the caller can
    organize how they like inside `linked_entities` — e.g.
    `{"runs": [...], "samples": [...], "tags": [...]}`. This keeps
    the API ergonomic without expanding the schema.
"""

from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, UUID4
from datetime import datetime
import hashlib
import json
import logging

from services.shared.db.deps import get_db, get_current_user, require_engineer_or_above
from services.shared.db.models import ELNEntry, User, Signature

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/eln", tags=["eln"])


# ============================================================================
# Pydantic Schemas
# ============================================================================


class ELNEntryBase(BaseModel):
    title: str
    body_markdown: str
    # Free-form JSON that organizes related items, e.g.:
    #   {"runs": [...], "samples": [...], "tags": ["yield", "investigation"]}
    linked_entities: Dict[str, Any] = {}


class ELNEntryCreate(ELNEntryBase):
    pass


class ELNEntryResponse(ELNEntryBase):
    id: UUID4
    organization_id: UUID4
    author_id: UUID4
    signed: bool
    signed_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class SignatureRequest(BaseModel):
    # Method label: "password" / "pkcs11" / etc. The actual signature
    # bytes are uploaded separately and referenced by signature_blob_uri.
    method: str = "password"
    signature_blob_uri: Optional[str] = None


class SignatureResponse(BaseModel):
    id: UUID4
    entry_id: UUID4
    signer_id: UUID4
    method: str
    signature_blob_uri: Optional[str] = None
    signed_at: datetime

    class Config:
        from_attributes = True


# ============================================================================
# ELN CRUD
# ============================================================================


@router.post("/", response_model=ELNEntryResponse, status_code=status.HTTP_201_CREATED)
def create_eln_entry(
    entry_in: ELNEntryCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create an ELN entry.

    **Permissions**: engineer, pi, admin
    """
    entry = ELNEntry(
        **entry_in.dict(),
        organization_id=current_user.organization_id,
        author_id=current_user.id,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


@router.get("/", response_model=List[ELNEntryResponse])
def list_eln_entries(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List ELN entries (auto-scoped to user's organization)."""
    entries = (
        db.query(ELNEntry)
        .filter(
            ELNEntry.organization_id == current_user.organization_id,
        )
        .order_by(ELNEntry.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )

    return entries


@router.get("/{entry_id}", response_model=ELNEntryResponse)
def get_eln_entry(
    entry_id: UUID4,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Get an ELN entry by ID."""
    entry = (
        db.query(ELNEntry)
        .filter(
            ELNEntry.id == entry_id,
            ELNEntry.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not entry:
        raise HTTPException(status_code=404, detail="ELN entry not found")

    return entry


@router.post(
    "/{entry_id}/sign", response_model=SignatureResponse, status_code=status.HTTP_201_CREATED
)
def sign_eln_entry(
    entry_id: UUID4,
    sig_in: SignatureRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Apply an e-signature to an ELN entry.

    The signature is recorded against the entry's content hash so the
    signed-entity is verifiable. Production systems will use PKI;
    `method="password"` is the dev/default scheme.

    **Permissions**: engineer, pi, admin (viewers must never e-sign).

    **Note**: Once signed, an entry cannot be re-signed.
    """
    entry = (
        db.query(ELNEntry)
        .filter(
            ELNEntry.id == entry_id,
            ELNEntry.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not entry:
        raise HTTPException(status_code=404, detail="ELN entry not found")

    if entry.signed:
        raise HTTPException(status_code=400, detail="Entry already signed")

    # Part 11 evidence: hash the body for tamper-detection AND persist the
    # exact signed content as a blob. With object storage configured the
    # blob (entry body + signer + timestamp) goes to MinIO/S3 and the row
    # stores its real URI; without it we fall back to the bare sha256:
    # marker (dev), never a fake URI.
    content_hash = hashlib.sha256(entry.body_markdown.encode()).hexdigest()
    blob_uri = sig_in.signature_blob_uri
    if not blob_uri:
        blob_uri = f"sha256:{content_hash}"
        try:
            from services.shared.storage import get_object_store
            from services.shared.storage import is_enabled as object_store_enabled

            if object_store_enabled():
                signed_payload = json.dumps(
                    {
                        "entry_id": str(entry_id),
                        "organization_id": str(current_user.organization_id),
                        "signer_id": str(current_user.id),
                        "method": sig_in.method,
                        "content_sha256": content_hash,
                        "body_markdown": entry.body_markdown,
                        "signed_at": datetime.utcnow().isoformat(),
                    },
                    indent=2,
                ).encode()
                store = get_object_store()
                store.ensure_bucket()
                key = (
                    f"eln-signatures/{current_user.organization_id}/"
                    f"{entry_id}/{content_hash[:16]}.json"
                )
                store.upload_bytes(signed_payload, key, content_type="application/json")
                blob_uri = f"s3://{store.bucket}/{key}"
        except Exception as exc:  # noqa: BLE001 — evidence upload is best-effort
            logger.warning("ELN signature blob upload failed (%s); storing hash only", exc)

    signature = Signature(
        organization_id=current_user.organization_id,
        entry_id=entry_id,
        signer_id=current_user.id,
        method=sig_in.method,
        signature_blob_uri=blob_uri,
    )
    db.add(signature)

    entry.signed = True
    entry.signed_at = datetime.utcnow()

    db.commit()
    db.refresh(signature)
    return signature

"""
LIMS API - Recipes endpoints with approval workflow.

Schema reconciliation note (Session 2.1c, 2026-05-02):

    The earlier version of this router was authored against a planned
    schema (Recipe.method, Recipe.description, Recipe.parameters,
    RecipeStatus.PENDING_APPROVAL, RecipeApproval.approver_role,
    RecipeApproval.approved_at). The actual model in
    services/shared/db/models.py has none of those — its Recipe row is
    just (name, version, status, owner_id, sop_id, params), with
    method-name + measurement parameters all stored inside the JSON
    `params` blob. RecipeStatus = {DRAFT, APPROVED, RETIRED}.

    seed_demo.py writes the model schema; alembic migrations 0001-0005
    produce it; the frontend uses `<any>`-typed payloads. So the router
    was the only thing carrying the wrong shape, and we bend it to
    match the model.

    Behavioral consequence: the "pending approval" state is now
    represented by an open RecipeApproval row (state=PENDING) attached
    to a recipe whose own status is still DRAFT — not by a separate
    PENDING_APPROVAL recipe state. This matches how RecipeApproval was
    actually designed (`state` defaults to PENDING; it's the approval
    that's pending, not the recipe).
"""

from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel, UUID4
from datetime import datetime

from services.shared.db.deps import (
    get_db,
    get_current_user,
    require_engineer_or_above,
    require_pi_or_admin,
)
from services.shared.db.models import Recipe, RecipeStatus, RecipeApproval, ApprovalState, User

router = APIRouter(prefix="/api/recipes", tags=["recipes"])


# ============================================================================
# Pydantic Schemas
# ============================================================================


class RecipeBase(BaseModel):
    name: str
    version: str
    params: dict


class RecipeCreate(RecipeBase):
    sop_id: Optional[UUID4] = None


class RecipeUpdate(BaseModel):
    name: Optional[str] = None
    params: Optional[dict] = None


class RecipeResponse(RecipeBase):
    id: UUID4
    organization_id: UUID4
    status: RecipeStatus
    owner_id: UUID4
    sop_id: Optional[UUID4] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ApprovalRequest(BaseModel):
    comment: Optional[str] = None


class ApprovalResponse(BaseModel):
    id: UUID4
    recipe_id: UUID4
    approver_id: UUID4
    state: ApprovalState
    comment: Optional[str] = None
    signed_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


# ============================================================================
# Recipes CRUD
# ============================================================================


@router.post("/", response_model=RecipeResponse, status_code=status.HTTP_201_CREATED)
def create_recipe(
    recipe_in: RecipeCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Create a new recipe (status=draft).

    **Permissions**: engineer, pi, admin
    """
    recipe = Recipe(
        **recipe_in.dict(),
        organization_id=current_user.organization_id,
        owner_id=current_user.id,
        status=RecipeStatus.DRAFT,
    )
    db.add(recipe)
    db.commit()
    db.refresh(recipe)
    return recipe


@router.get("/", response_model=List[RecipeResponse])
def list_recipes(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    status_filter: Optional[RecipeStatus] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List recipes (auto-scoped to user's organization)."""
    query = db.query(Recipe).filter(Recipe.organization_id == current_user.organization_id)

    if status_filter:
        query = query.filter(Recipe.status == status_filter)

    recipes = query.order_by(Recipe.created_at.desc()).offset(skip).limit(limit).all()
    return recipes


@router.get("/{recipe_id}", response_model=RecipeResponse)
def get_recipe(
    recipe_id: UUID4,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Get recipe by ID."""
    recipe = (
        db.query(Recipe)
        .filter(
            Recipe.id == recipe_id,
            Recipe.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")

    return recipe


@router.put("/{recipe_id}", response_model=RecipeResponse)
def update_recipe(
    recipe_id: UUID4,
    recipe_in: RecipeUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Update a recipe.

    Cannot edit an approved recipe (create a new version instead).

    **Permissions**: engineer, pi, admin (and recipe must be owned by
    the requester unless they are pi/admin).
    """
    recipe = (
        db.query(Recipe)
        .filter(
            Recipe.id == recipe_id,
            Recipe.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")

    if recipe.status == RecipeStatus.APPROVED:
        raise HTTPException(
            status_code=400,
            detail="Cannot edit approved recipe. Create a new version instead.",
        )

    if recipe.owner_id != current_user.id and current_user.role.value not in ("admin", "pi"):
        raise HTTPException(status_code=403, detail="Not authorized to edit this recipe")

    update_data = recipe_in.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(recipe, field, value)

    db.commit()
    db.refresh(recipe)
    return recipe


@router.delete("/{recipe_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_recipe(
    recipe_id: UUID4,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_pi_or_admin),
):
    """Delete a recipe.

    Cannot delete approved recipes (retire them via PUT instead).

    **Permissions**: pi, admin
    """
    recipe = (
        db.query(Recipe)
        .filter(
            Recipe.id == recipe_id,
            Recipe.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")

    if recipe.status == RecipeStatus.APPROVED:
        raise HTTPException(
            status_code=400,
            detail="Cannot delete approved recipe. Retire it instead.",
        )

    db.delete(recipe)
    db.commit()


# ============================================================================
# Approval workflow
# ============================================================================


@router.post(
    "/{recipe_id}/request-approval",
    response_model=ApprovalResponse,
    status_code=status.HTTP_201_CREATED,
)
def request_approval(
    recipe_id: UUID4,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_engineer_or_above),
):
    """Open a pending RecipeApproval against a draft recipe.

    The recipe stays in DRAFT until a PI/admin approves the open
    approval row. There can only be one open approval per recipe.

    **Permissions**: engineer, pi, admin
    """
    recipe = (
        db.query(Recipe)
        .filter(
            Recipe.id == recipe_id,
            Recipe.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")

    if recipe.status != RecipeStatus.DRAFT:
        raise HTTPException(
            status_code=400,
            detail=f"Recipe is in status={recipe.status.value}; only draft recipes can request approval.",
        )

    # Reject duplicate open approvals
    existing = (
        db.query(RecipeApproval)
        .filter(
            RecipeApproval.recipe_id == recipe_id,
            RecipeApproval.state == ApprovalState.PENDING,
        )
        .first()
    )
    if existing:
        raise HTTPException(
            status_code=409,
            detail="An approval is already pending for this recipe.",
        )

    approval = RecipeApproval(
        organization_id=current_user.organization_id,
        recipe_id=recipe_id,
        # approver_id is NOT NULL by schema; while state==PENDING it holds
        # the REQUESTER and must not be read as an approver. Both /approve
        # and /reject overwrite it with the acting PI/admin (verified in
        # Phase 1.4) — a PENDING approval has no approver yet, by definition.
        approver_id=current_user.id,
        state=ApprovalState.PENDING,
    )
    db.add(approval)
    db.commit()
    db.refresh(approval)
    return approval


@router.post(
    "/{recipe_id}/approve", response_model=ApprovalResponse, status_code=status.HTTP_201_CREATED
)
def approve_recipe(
    recipe_id: UUID4,
    approval_in: ApprovalRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_pi_or_admin),
):
    """Approve a recipe (closes the open pending approval; flips recipe to APPROVED).

    **Permissions**: pi, admin
    """
    recipe = (
        db.query(Recipe)
        .filter(
            Recipe.id == recipe_id,
            Recipe.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")

    pending = (
        db.query(RecipeApproval)
        .filter(
            RecipeApproval.recipe_id == recipe_id,
            RecipeApproval.state == ApprovalState.PENDING,
        )
        .first()
    )

    if not pending:
        raise HTTPException(
            status_code=400,
            detail="No pending approval for this recipe. Call /request-approval first.",
        )

    pending.state = ApprovalState.APPROVED
    pending.approver_id = current_user.id
    pending.comment = approval_in.comment
    pending.signed_at = datetime.utcnow()

    recipe.status = RecipeStatus.APPROVED

    db.commit()
    db.refresh(pending)
    return pending


@router.post(
    "/{recipe_id}/reject", response_model=ApprovalResponse, status_code=status.HTTP_201_CREATED
)
def reject_recipe(
    recipe_id: UUID4,
    approval_in: ApprovalRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_pi_or_admin),
):
    """Reject a recipe's pending approval. Recipe stays in DRAFT.

    **Permissions**: pi, admin
    """
    recipe = (
        db.query(Recipe)
        .filter(
            Recipe.id == recipe_id,
            Recipe.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")

    pending = (
        db.query(RecipeApproval)
        .filter(
            RecipeApproval.recipe_id == recipe_id,
            RecipeApproval.state == ApprovalState.PENDING,
        )
        .first()
    )

    if not pending:
        raise HTTPException(
            status_code=400,
            detail="No pending approval for this recipe.",
        )

    pending.state = ApprovalState.REJECTED
    pending.approver_id = current_user.id
    pending.comment = approval_in.comment or "Rejected"
    pending.signed_at = datetime.utcnow()

    db.commit()
    db.refresh(pending)
    return pending


@router.get("/{recipe_id}/approvals", response_model=List[ApprovalResponse])
def get_recipe_approvals(
    recipe_id: UUID4,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Get all approval rows (history) for a recipe."""
    recipe = (
        db.query(Recipe)
        .filter(
            Recipe.id == recipe_id,
            Recipe.organization_id == current_user.organization_id,
        )
        .first()
    )

    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")

    approvals = (
        db.query(RecipeApproval)
        .filter(
            RecipeApproval.recipe_id == recipe_id,
        )
        .order_by(RecipeApproval.created_at.desc())
        .all()
    )

    return approvals

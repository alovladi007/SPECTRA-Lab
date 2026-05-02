# LIMS Schema Decision (Session 2.1c, 2026-05-02)

## Context

When the LIMS routers (`services/lims/app/api/{recipes,eln,sops,samples}.py`) were wired in Session 2.1, the integration tests in 2.1b surfaced that the routers had been authored against a different schema than what the actual SQLAlchemy models in `services/shared/db/models.py` define. Specifically:

| Router expected | Model has |
|---|---|
| `Recipe.method`, `Recipe.description`, `Recipe.parameters` | `Recipe.params` (JSON), no `method`/`description` columns |
| `RecipeStatus.PENDING_APPROVAL` | `RecipeStatus = {DRAFT, APPROVED, RETIRED}` |
| `RecipeApproval.approver_role`, `RecipeApproval.approved_at` | `RecipeApproval.state, comment, signed_at, signature_blob_uri` |
| `ELNEntry.tags`, `ELNEntry.linked_runs`, `ELNEntry.linked_samples`, `ELNEntry.is_signed` | `ELNEntry.linked_entities` (JSON dict), `signed`, `signed_at` |
| `Signature.signature_hash`, `Signature.content_hash` | `Signature.method`, `signature_blob_uri` |

Sample and SOP routers matched the models already.

## Decision

**The routers were brought in line with the models.** The models were left untouched.

## Rationale

Three forces all pulled in the same direction:

1. **`seed_demo.py` writes the model schema as-is** (lines 355-414). It writes `params={"method": ..., ...}`, `linked_entities={"runs": [...]}`, `signed=True`, `signed_at=...`, `RecipeStatus.{APPROVED, DRAFT, RETIRED}`. Switching the models would have required rewriting the demo seeder and would have broken any environment already seeded.

2. **Alembic migrations 0001–0005 produce the model schema.** Switching the models would have required generating new migrations on top of the existing chain — and the chain is already known to have content drift that Phase 3 / Session 3.1 owns. Adding more changes to that chain before Phase 3 lands would compound the problem.

3. **The frontend uses `<any>`-typed payloads** (`apps/web/src/lib/api.ts`). Whatever JSON shape the routers accept, the frontend will send. The frontend is therefore neutral on this decision; it has no schema commitment yet.

The model schema is also the more flexible long-term choice:

- `Recipe.params` as a JSON blob lets each measurement method describe its own parameter shape without column proliferation. The "method name" lives inside the params dict (e.g. `{"method": "PECVD", "temp_C": 300}`), exactly as `seed_demo.py` writes it.
- `ELNEntry.linked_entities` as a JSON dict lets callers organize related items however they want — `{"runs": [...], "samples": [...], "tags": [...]}` is a convention, not a schema constraint.
- `Signature.method + signature_blob_uri` describes signature provenance ("password" vs "pkcs11" + a reference to the actual signature bytes in object storage) rather than embedding a hash.

## Behavioral consequences

**Recipe approval workflow now uses `RecipeApproval.state` for "pending" semantics**, not a `Recipe.status = PENDING_APPROVAL`:

- A recipe stays in `DRAFT` while awaiting approval.
- `POST /api/recipes/{id}/request-approval` creates an open `RecipeApproval` row with `state=PENDING`. The recipe's own status doesn't change.
- `POST /api/recipes/{id}/approve` (PI/admin only) flips both: the approval row to `APPROVED` and the recipe's status to `APPROVED`.
- `POST /api/recipes/{id}/reject` flips the approval row to `REJECTED` and leaves the recipe in `DRAFT`.

This is closer to how `RecipeApproval.state` was originally designed (it defaults to `PENDING` per the model) and removes the need for an extra recipe status.

## Things that did NOT change

- `Sample` model and router were already in agreement. No work needed.
- `SOP` model and router were already in agreement. No work needed.
- The frontend continues to send `<any>`-typed payloads to the LIMS API. When type-safe API clients are introduced (Phase 8 with OpenAPI codegen), they'll be generated from the now-correct router schemas.

## Test impact

All 10 tests in `services/lims/tests/integration/test_lims_routers.py` now pass. The 5 that were `xfail`-marked in 2.1b have flipped to passing.

## What this didn't fix

The 20 failing tests in `services/shared/tests/test_guards.py`, `test_calibration.py`, `test_auth.py` (surfaced when 2.1b unblocked the SQLite fixture) are unrelated to the LIMS router/model alignment. Some are field-name drift inside the shared test fixtures (similar to the `full_name`/`name` and `is_active` issues 2.1b already fixed); some are model/test mismatches in their own areas. They'll be addressed individually as their respective sessions land — `test_calibration.py` failures probably resolve when Phase 3 unblocks calibration migrations, and `test_guards.py` failures relate to RBAC enforcement that Phase 4 owns.

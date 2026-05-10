# Multi-tenancy guards audit — Phase 4 / Session 4.3

**Date:** 2026-05-09
**Status:** Audit complete; 13 violations identified in analysis service. Fixes follow in this same session.
**Threat model:** A user authenticated as org A must not be able to read or write data belonging to org B. SQL queries must filter on `org_id`. The org_id must come from the authenticated user's token, NOT from a query parameter or request body. When a resource exists but belongs to another org, the response must be 404 (not 403, not 200) so existence isn't leaked.

## Summary

84 endpoints audited across `services/lims/app/api/`, `services/process_control/app/{api,routers}/`, and `services/analysis/app/routers/`.

| Status | Count |
|---|---|
| ✅ PASS | 67 |
| ⚠️ Public (intentionally global) | 0 |
| ❌ Violation | 13 |

**LIMS routers (23 endpoints): all PASS.** Use `current_user.organization_id` from shared auth, filter WHERE org_id, return 404 on cross-org.

**Process Control routers (~30 endpoints): all PASS.** Use PC-local auth's `user.org_id` + `require_org_access(...)`. SPC/VM endpoints in `app/api/endpoints.py` use shared auth (consistent with their Session 2.2 wiring).

**Analysis service: 13 violations across two files.**
- `services/analysis/app/routers/cvd.py` — 8 endpoints have no auth dependency at all
- `services/analysis/app/routers/spc.py` — 3 endpoints accept `org_id` query parameter (spoofable); 1 missing org filter on series lookup

## Violations

### Category 1: missing auth dependency in `routers/cvd.py`

These endpoints accept all requests, including unauthenticated ones. No `current_user` dependency, no SQL filter on `org_id`.

| # | Endpoint | Verb | Issue |
|---|---|---|---|
| 1 | `/api/v1/cvd/process-modes/{id}` | GET | No auth; reads anyone's process mode |
| 2 | `/api/v1/cvd/process-modes/{id}` | PATCH | No auth; modifies anyone's process mode |
| 3 | `/api/v1/cvd/recipes` | POST | No auth; INSERT with no `org_id` set (NULL FK) |
| 4 | `/api/v1/cvd/recipes/{id}` | GET | No auth; reads anyone's recipe |
| 5 | `/api/v1/cvd/recipes/{id}` | PATCH | No auth; writes anyone's recipe |
| 6 | `/api/v1/cvd/runs` | POST | No auth; INSERT with no `org_id` set |
| 7 | `/api/v1/cvd/runs/{id}` | GET | No auth; reads anyone's run |
| 8 | `/api/v1/cvd/runs/{id}` | PATCH | No auth; writes anyone's run |

**Fix:** Add `current_user: User = Depends(get_current_user)` (or `require_engineer_or_above` for writes), filter `org_id == current_user.organization_id` on all SELECT, set `org_id=current_user.organization_id` on all INSERT.

### Category 2: spoofable `org_id` query parameter

| # | Endpoint | Verb | Issue |
|---|---|---|---|
| 9 | `/api/v1/spc/series` | GET | `org_id` is a query param; caller can request any org's series |
| 10 | `/api/v1/spc/violations` | GET | Same |
| 11 | `/api/v1/cvd/recipes` (list) | GET | `org_id`/`organization_id` query params (also covered by #6's no-auth) |
| 12 | `/api/v1/cvd/runs` (list) | GET | `org_id` query param (also covered by #8's no-auth) |

**Fix:** Remove the query parameters. Read `org_id` from `current_user.organization_id` only.

### Category 3: missing org filter on entity lookup

| # | Endpoint | Verb | Issue |
|---|---|---|---|
| 13 | `/api/v1/spc/series/{series_id}/points` | GET | Has auth, but the series WHERE clause is `id == series_id` only — no `org_id` check. Cross-org users can read any series's points. |

**Fix:** Add `series.org_id == current_user.organization_id` to the SELECT.

## Mixed-auth-system note (not a violation)

`services/process_control/app/routers/ion.py:GET /api/ion/dose-profiles/{id}` reads `ImplantDoseProfile` from the shared DB (which carries `organization_id`) but uses PC-local auth's `user.org_id` for the comparison. Works correctly if the two values are kept in sync. Phase 4.4 will plan a unified-auth migration; until then, this is acceptable but coupled.

## Resolution

Phase 4.3 fixes all 13 violations in this same session. The fixes are mechanical:

- **Category 1 (cvd.py 1-8):** Add `current_user` dependency with the right role guard, filter / set `org_id` from `current_user.organization_id`, return 404 on cross-org IDs.
- **Category 2 (cvd.py + spc.py 9-12):** Drop the spoofable query parameters. Use `current_user.organization_id` exclusively.
- **Category 3 (spc.py 13):** Add the org filter to the series lookup.

After fixes, the cross-org test fixture in `tests/integration/test_multitenancy.py` exercises every read endpoint with a token from a different org and asserts 404.

## Patterns observed

- **LIMS is the gold standard.** Every endpoint follows the same pattern: `Depends(get_current_user)` → `WHERE organization_id == current_user.organization_id` → 404 on miss. The 2.1c rewrite locked this in.
- **Process Control's modern routers are clean.** PC has its own auth (`user.org_id`) but the discipline is the same — `require_org_access()` everywhere, 404 on miss.
- **Analysis service is the weak link.** The CVD and SPC routers in `services/analysis/app/routers/` look like early-prototype code that was never hardened. The 8 fully-public CVD endpoints are the most severe — they predate the multi-tenancy guards entirely.
- **Naming inconsistency.** `org_id` (PC, analysis) vs `organization_id` (LIMS, shared DB) is a recurring confusion. Phase 4.4 / 5.x cleanup item.

## Out of scope for 4.3

- WebSocket endpoints in `services/process_control/app/routers/websocket.py` — these stream real-time telemetry; the multi-tenancy guard there should be at connection-handshake time, not per-message. Separate audit pass.
- Background Celery tasks — they don't have HTTP request context, so the threat model is different (they trust the dispatcher's org_id).
- The auth modules themselves — scoped to multi-tenancy check on data endpoints only.

## Verification

A new `tests/integration/test_multitenancy.py` lands in this session. It:

1. Creates two orgs and an engineer-role user in each (via the existing `services/shared/tests/conftest.py` fixtures).
2. For each fixed endpoint, calls it with org-A's token using a resource ID from org B.
3. Asserts 404 (not 403, not 200, not 500).

Tests are marked `@pytest.mark.integration` and use the same `JSONBCompat` SQLite fixture pattern from Session 2.1b.

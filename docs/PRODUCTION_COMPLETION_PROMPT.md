# SPECTRA-Lab — Production Completion Prompt

_Authored 2026-07-09 from a 5-dimension deep audit (backend, frontend, infra/deploy,
data+security, testing/CI) of `main` @ post-#120. Hand this entire document to a
fresh Claude Code session (or work it yourself) to take the platform from
"functionally whole in dev" to production-grade. Every finding below was verified
against the code with file:line references — nothing is speculative._

---

## How to work (non-negotiable conventions — these made the remediation succeed)

1. **Prove, don't assert.** Every change is verified live before merge: backends
   through the `:3011` dev proxy with a real login (`admin@demo.lab/admin123`
   after `make seed-db`), plus the relevant test suite. "It should work" is not done.
2. **One branch on origin.** Only `main` lives on the remote plus at most ONE
   in-flight PR branch. Branch → PR → all CI checks green → squash-merge
   `--delete-branch` → next item. Never stack unmerged branches.
3. **No fabrication, ever.** A surface either computes/serves real data, returns an
   honest `400/503`, renders an honest empty state, or carries an explicit
   `<DemoBanner>`. Never silent fakes, never hardcoded "looks-real" values.
4. **CI must mean something.** Never add `continue-on-error` to hide a failure.
   If a check can't gate yet, say so in the PR and file the unblock.
5. **Docs in the same PR.** `README.md` / `docs/REMEDIATION_STATUS.md` updated with
   the change that makes them true.
6. **Tests with every behavior change**, runnable in CI (SQLite-compatible via
   `services/shared/db/types.py` shims where the unit job has no Postgres).
7. Commit trailer: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.

Dev stack: Docker `spectra-db` (:5435) + `spectra-redis` (:6381); backends
analysis :8001 / lims :8002 / process_control :8003 (see `Makefile` serve-*
targets for PYTHONPATH quirks); frontend `apps/web` dev proxy :3011.

---

## Phase 0 — SECURITY LOCKDOWN (do first; these are exposures, not gaps)

### 0.1 Eliminate anonymous write endpoints (~76 endpoints)
No global auth middleware exists (`services/analysis/app/main.py:136-155` — stack
is RequestID+Session+CORS only); auth is per-endpoint `Depends`. These routers
have **zero** auth:
- `services/analysis/app/modules/cmp/routers.py` — all 19 endpoints (ingest at
  `:23,:36,:48…` accepts a **server-side `file_path`** → unauthenticated
  arbitrary-path ingest).
- `services/analysis/app/routers/diffusion.py` — 29 endpoints; `org_id` is a
  **client-supplied query param** (`:136`, filter `:149`) and omitting it returns
  ALL orgs' rows. Same pattern in `routers/oxidation.py` (`:86,:264`).
- `services/process_control/app/api/safety_endpoints.py` — 18 endpoints, zero
  `Depends`: anyone reaching :8003 can approve safety requests (`:211`), write
  calibration records (`:96`), and forge audit entries.
- `services/analysis/app/api/v1/fair_routes.py:38` — unauthenticated export.
- Unauthenticated WebSockets: `routers/cvd.py:729`, `routers/diffusion.py:712`
  (process_control's `routers/websocket.py:82` `authenticate_websocket` is the
  in-repo pattern to copy).
- ML compute routers (automl/ab_testing/explainability/monitoring, optical,
  structural, simulation) — unauthenticated compute; gate with `get_current_user`.

**Do:** add `Depends(get_current_user)` everywhere; derive org from
`current_user.organization_id`, delete every client-supplied `org_id` param;
token-auth the two websockets. **Accept:** grep proves no analysis/lims/pc route
mutating org data lacks auth; curl without token → 401 on every listed route;
existing pages still work through :3011 (they already send Bearer tokens).

### 0.2 RBAC on writes (viewer must not mutate)
Analysis has **110 write endpoints, only 18 role-guarded**. A `VIEWER` can
currently e-sign ELN entries (`services/lims/app/api/eln.py:164` — 21 CFR Part 11
surface!), create custody events (`custody.py:71`), mutate samples/sops/recipes.
The correct pattern already exists in-repo: `services/process_control/app/auth.py`
(`require_permission`) and `lims/api/recipes.py` (`require_engineer_or_above`,
`require_pi_or_admin`). **Do:** sweep every write endpoint in lims + analysis to a
role guard (engineer+ for writes; PI/admin for approvals/signatures/deletes).
**Accept:** a `viewer@demo.lab` token gets 403 on every write; an integration test
per service asserts the viewer-403 and engineer-200 matrix.

### 0.3 Secrets & seed hygiene
- `services/process_control/app/auth.py:22` reads `JWT_SECRET_KEY` via plain
  `os.getenv(..., "dev-secret-key-change-in-production")` — **no `require_secret`,
  insecure default, and a different var name** than analysis/lims (`JWT_SECRET`).
  Unify on `JWT_SECRET` + `require_secret()` (`services/shared/config.py:59`).
- `seed_demo.py` plants `admin@demo.lab/admin123` (ADMIN) with **no production
  guard** (`:114-119`). Add a hard refusal when `ENVIRONMENT=production` (same for
  `services/analysis/scripts/seed_{cvd,diffusion}_data.py`, which also call
  `create_all` — remove that, schema is alembic-owned).
- Delete or fix weak literals: `infra/docker/docker-compose.yml` (`postgres`,
  `minioadmin`, grafana `admin`), `docker-compose.yml:54-55` keycloak
  `admin/admin` (env-parameterize), stale `docker-compose.old.yml`.
- JWT hardening: add `jti` + a Redis revocation list checked in
  `decode_dev_token` (`services/shared/auth/jwt.py:203`); rotate refresh tokens on
  use (current 7-day refresh is stateless and irrevocable, `jwt.py:319-352` — it
  also re-mints from payload with a "should fetch fresh user data" TODO).

---

## Phase 1 — BROKEN CORE EXECUTION PATHS (features that look wired but cannot run)

### 1.1 CVD Celery split-brain (the single biggest functional bug)
`services/analysis/app/tasks/cvd_tasks.py:93-96` creates a **second, rogue**
`Celery("cvd_platform", broker="redis://localhost:6379/0", …)` with hardcoded
broker/backend, and `:111` hardcodes
`DATABASE_URL="postgresql+asyncpg://user:password@localhost:5432/cvd_platform"`.
`execute_cvd_run` registers on the rogue app, but the real worker runs
`app.tasks.celery_app` — so `routers/cvd.py:422` `.delay()` publishes where no
worker listens: CVD runs 500 or sit QUEUED forever. Also `cvd_tasks.py:1071`
reassigns a beat schedule on the rogue app (never fires) pointing at
`pending_implementation` stubs (`:1027,:1039,:1055`), and
`tasks/cvd_orchestration.py:17` imports a nonexistent `SimulationParameters` →
module unimportable, its tasks never registered.
**Do:** delete the rogue app; bind all cvd tasks to the shared `celery_app`
(env-driven broker); use the shared async engine (env `DATABASE_URL`); fix or
remove cvd_orchestration; delete the dead beat entries or implement them.
**Accept:** submit a CVD run through :3011 → worker executes it → run status
transitions QUEUED→RUNNING→COMPLETED in the DB; a unit test asserts every task in
`app/tasks/*` is registered on `celery_app`.

### 1.2 process_control async layer has no worker and no persistence
- No pc Celery worker exists in `docker-compose.yml` (the only worker builds from
  the analysis image, queues `cvd_runs,diffusion_runs,…`). `ion.py:240` /
  `rtp.py:278` enqueue to queues nothing consumes — and `celery_safe.best_effort`
  correctly protects the API but means nobody notices nothing runs.
- `services/process_control/app/models/job.py:157` — `JobStore._jobs` is an
  **in-memory dict**: worker-side `update_job` would be invisible to the API
  process anyway.
- `api/safety_endpoints.py` keeps calibration records, safety approvals and its
  audit trail in module-level dicts (`:115,:125,:194,:214,:412,:468`) — lost on
  restart.
**Do:** add a `pc-worker` compose service (queues `ion,rtp`); persist JobStore to
Redis (fast) or a `jobs` table (durable — preferred, it also fixes multi-replica);
move safety/calibration state to real tables (migration required).
**Accept:** ion + RTP runs submitted via :3011 actually execute and report
progress/status across process boundaries; safety approvals survive a service
restart.

### 1.3 ML endpoints that crash on any valid input
- `api/v1/ml/explainability.py:107` instantiates `ModelEvaluator(model=…, …)` but
  the stub's signature is `(self, model_path=None)` (`ml/eval/eval.py:32-49`) →
  TypeError.
- `api/v1/ml/ab_testing.py:122` calls `WinRateTournament(models=…, …)` /
  `.run()`; the stub takes no args and only has `run_tournament()`
  (`ml/eval/winrate_tournament.py:35-42`) → TypeError.
- `ml/automl/model_selection/auto_selector.py:100` raises NotImplementedError for
  unsupported task types — unhandled 500.
**Do:** implement or honestly-503 these paths (convention #3); add request tests.

### 1.4 Feature completeness fixes
- CMP router parity (`modules/cmp/routers.py` vs pvd): add `GET /runs` (list),
  `GET /spc/configs`, `DELETE /spc/config` (+ the auth from 0.1). The CMP MES
  pages currently show a status panel only because list-runs doesn't exist.
- ELN signature blob: `lims/api/eln.py:191` stores only `sha256:` hash — persist
  the signed content blob to MinIO via `services/shared/storage/object_store.py`
  and store the real URI (Part 11 evidence).
- `lims/api/recipes.py:298` — `approver_id=current_user.id  # placeholder` writes
  the requester into the approver field; verify/fix the approval flow.
- Delete dead code: `api/chemical_routes.py` (standalone app, unmountable import),
  `methods/spc/spc_hub.py:1402` (router defined inside a function, never mounted).

---

## Phase 2 — DATA LAYER INTEGRITY

### 2.1 Kill the metadata islands (root cause of all drift)
`alembic/env.py:15-16,37` imports **only** `services.shared.db.models` → 
autogenerate is blind to ~55 mapped tables. Three files use a **local
`declarative_base()`**: `app/simulation/models.py:12`,
`app/methods/ml/vm_ml_hub.py:90`, `app/methods/ml/enhanced_ml.py:154` — their
**15 tables have no migration at all** (feature_store, model_predictions,
drift_reports, anomaly_detections, maintenance_predictions, model_explanations,
prediction_logs, ab_tests, automl_experiments, simulation_audit, batch_jobs,
kpi_measurements, spc_violations, maintenance_recommendations,
calibration_results) and `ml_models` is defined **three times** with different
schemas (`shared/db/models.py:1129`, `vm_ml_hub.py:160`, `enhanced_ml.py:323`).
Also `app/simulation/database.py:22-31` runs its own engine/sessionmaker →
writes bypass the audit listener; same for `tasks/cvd_tasks.py:113` async engine
and `tasks/retention.py:143`.
**Do:** move all island models onto the shared `Base`; resolve `ml_models` to ONE
definition; make `alembic/env.py` import every model module (shared + analysis
cvd/diffusion/oxidation/stdf/calibration/pdm/cmp/pvd + pc equipment/iv_sweep +
the former islands); write migration 0016 creating the 15 missing tables (with
`organization_id` + RLS); route all engines through the audited shared factory.
**Accept:** `alembic upgrade head` on a fresh DB == `Base.metadata` exactly
(extend the existing migration-test to diff schema vs metadata); autogenerate on
an untouched tree produces an EMPTY migration.

### 2.2 Tenant isolation completion
- `pvd_*` (8) + `cmp_*` (19) tables have **no `organization_id` column at all**
  (`modules/{pvd,cmp}/models.py`) → zero isolation. Add the column (backfill to
  demo org), FK, index, RLS policy — mirror migration 0010's pattern.
- `cvd_*` (8) / `diffusion_*` (7) / `oxidation_*` (4) have the column but named
  **`org_id`** (e.g. `app/models/cvd.py:144`) — RLS was never applied and
  `OrgSession` keys on `organization_id` (`deps.py:296`) so it skips them.
  Rename to `organization_id` (migration + model sweep) and add RLS.
**Accept:** an integration test proves org-A token cannot read org-B rows on one
representative table per family (pvd, cmp, cvd, diffusion, oxidation).

---

## Phase 3 — FRONTEND: MAKE `next build` PASS, THEN MAKE IT DEPLOYABLE

### 3.1 Production build (currently impossible)
`next.config.js` sets `output:'standalone'` with NO ignore flags, so build halts
on the **512 tsc errors** and then **14 ESLint errors**:
- Lint errors (fix these first, ~1 hr): `cvd/workspace/page.tsx:679,768,826` (6×
  unescaped entities), `electrical/bjt-advanced/page.tsx:403` (2×),
  `components/lims/index.tsx:1088` (2×), `manufacturing/diffusion/page.tsx:394`,
  `simulation/diffusion/page.tsx:394`, `stdf/page.tsx:272` (2× jsx-a11y).
- tsc debt is concentrated: `session6-components.tsx` (73),
  `session5-components.tsx` (51), `session7_optical_ui_components.tsx` (41),
  `electrical/advanced/page.tsx` (33), `components/lims/index.tsx` (22) = 220 of
  512. Codes: TS2322 (267, mostly UI-primitive prop types), TS2339 (149).
  Fix in tranches, ratcheting `apps/web/tsc-baseline.txt` DOWN with each PR
  (512→400→250→100→0). Fixing the shared UI-primitive prop types (Button/Badge
  variants) will collapse hundreds at once.
**Accept:** `npx next build` completes with zero errors and CI gains a
`web-build` job that gates (also produces the standalone artifact the Docker
image needs).

### 3.2 Security + dependency updates
- `next` 14.0.4 carries a **critical CVE set** (SSRF in Server Actions, cache
  poisoning, middleware auth-bypass). Upgrade to ≥14.2.35 (stay on 14.x).
- Prod-runtime audit after that should show 0 critical/high
  (`npm audit --omit=dev`). Fix the `react-is ^19.2.0` vs React 18 skew.

### 3.3 Deploy-breaking hardcoding
- CVD pages fetch absolute `http://localhost:8001` from the browser:
  `cvd/page.tsx:44,55`, `cvd/runs/[id]/page.tsx:62,76,90,104`,
  `cvd/recipes/page.tsx:78,87`, `cvd/runs/page.tsx:77`,
  `cvd/results/[id]/page.tsx:59` → proxy-relative (the `isBrowser ? '' : env`
  pattern used everywhere else).
- WebSockets hardcode `ws://localhost`: `hooks/useCVDWebSocket.ts:57`,
  `rtp/RTPRunMonitor.tsx:112`, `ion/IonRunMonitor.tsx:93`. Introduce
  `NEXT_PUBLIC_WS_URL` (+ wss:// on https) since Next rewrites can't proxy WS.
- Default-prop localhost in `ELNLIMSIntegration.tsx:106,112`,
  `CalibrationBadges.tsx:60`, `WaferLotExplorer.tsx:83`, `FAIRExportButton.tsx:119`.
- `next.config.js` rewrite destinations are literal `http://localhost:800x` and
  **standalone runs rewrites in production** — parameterize via env
  (`ANALYSIS_INTERNAL_URL` etc.) so the same image works in compose
  (`http://analysis:8001`) and k8s (service DNS). This also fixes the compose
  `web` container, whose server-side proxying currently ECONNREFUSEDs
  (rewrites resolve `localhost` to the web container itself).

### 3.4 Dead controls & orphan routes (honesty + completeness)
- Wire or remove: global search input + fake `⌘K` badge (`AppHeader.tsx:59-66` —
  no handler anywhere; see Phase 6.1 for the real search), header
  Command/Help/Profile/Settings/"Mark all read"/"View all" buttons.
- PVD/CMP pages have **zero working buttons** (Refresh/New Run/Add Tool/Create
  Recipe across `process-control/{pvd,cmp}/page.tsx` and
  `dashboard/manufacturing/{pvd,cmp}/page.tsx`) — wire Refresh (refetch) now;
  New Run/Recipe need Phase 6.3 backends; until then remove or disable-with-title.
- Dead exports: `cvd/results/[id]/page.tssx:175`, `cvd/runs/[id]/page.tsx:261`.
- Orphan-route triage: add to nav (they're real): `/dashboard/electrical/advanced`,
  `/process-control/instruments`, `/cvd/recipes`, `/cvd/runs`,
  `/dashboard/chemical/xps-xrf`. Delete or complete the 5-line stubs
  (`structural/{afm,sem,tem,optical-microscopy}`).
- Decide dark mode: currently half-wired (no `darkMode` key, no toggle, hardcoded
  `bg-white` header + `bg-gray-900` sidebar over media-query body). Either finish
  (next-themes + `darkMode:'class'` + sweep) or strip the `dark:` variants.

---

## Phase 4 — TESTING DEPTH (make green mean tested)

### 4.1 Unblock the ~437 dormant process_control tests (2-file fix)
`models/equipment.py:40,64,66,134,136,142,186,188,194` and
`models/iv_sweep.py:25,57,59,65` import raw `postgresql.UUID/JSONB`. Swap to
`UUIDCompat/JSONBCompat` from `services/shared/db/types.py` (its docstring
explicitly supports the `UUID(as_uuid=True)` call shape). Then add
`services/process_control/tests/unit` (19 more files, ~418 tests) to the CI unit
job and `tests/integration` (19 tests) to the integration job.
Also add `services/shared/tests` (87 tests — currently run NOWHERE) to CI.

### 4.2 Fix the hollow gates
- **`CI Status` aggregate** (`ci.yml:403-421`) omits `integration-test`,
  `docker-build`, `backup-script-sync` from `needs` + the `if` — a LIMS failure or
  broken image does NOT fail "CI Status". Add all three.
- **Coverage floor is fake for half the platform**: only analysis+shared are
  measured (54.85%); `process_control/app` and `lims/app` contribute zero
  statements. After 4.1, run pc under coverage; give the integration job
  `--cov=services/lims/app --cov-fail-under=<measured>`; consider per-package
  floors. Delete the stale committed `coverage.xml`.
- Decide the three advisory masks (mypy, Safety, Bandit): fix-and-gate mypy on
  the two services it scans; gate Bandit at medium+; keep Safety advisory
  (network-dependent) but surface its report.

### 4.3 Repo-root test tree cleanup
Delete the 11 stale session-named collection-error files + 4 dead session helper
modules in `tests/integration/`, the broken `tests/unit/test_core_infrastructure.py`
(smart-quote SyntaxError), and `tests/test_{cmp,pvd}_module.py` (`No module named
'app'`) — or fix imports where cheap. **Salvage** the 4 that collect cleanly
(`test_multitenancy.py`, `test_recipe_approval_workflow.py`,
`test_sample_workflow.py`, `test_session5_electrical_workflows.py`, 35 tests)
into the integration job.

### 4.4 The 38 skipped "executable specs" are real bugs — fix the bugs
Notably: **Deal-Grove constants off ~1000×**, FAIR checksum non-determinism +
missing `dc:subject`, SPC/FDC/R2R streaming API mismatch. Un-skip as each is fixed.

### 4.5 Frontend tests (currently zero)
Add the CI `web-build` gate (3.1), then a minimal Playwright smoke: login →
dashboard renders with real health indicator → one characterization POST returns
a plotted result → LIMS custody create/list round-trip. Run against compose in a
nightly or per-PR job.

---

## Phase 5 — DEPLOYABILITY (compose truth, k8s reality, CD)

### 5.1 Compose correctness
- Web rewrites → env-driven internal URLs (3.3) + add `process_control` to web's
  `depends_on`.
- Backend Dockerfiles → multi-stage, non-root, `HEALTHCHECK`, and **bake
  `alembic.ini` + `alembic/` into the analysis image** (k8s migrations are
  currently impossible: the init container runs `alembic upgrade head` in an
  image that contains no alembic files).
- Add the pc-worker service (1.2). Consider `web` prod-image variant in compose.

### 5.2 k8s: from aspirational to appliable
Currently only the analysis Deployment exists and it cannot boot:
- `k8s/base/analysis-deployment.yaml:105` injects `JWT_SECRET_KEY` but the app
  requires `JWT_SECRET` → `require_secret` raises → CrashLoopBackOff.
- `containerPort/probes = 8000` but image CMD is `--port 8001`; readiness hits
  `/ready` which **does not exist** (only `/health`).
- `serviceAccountName: analysis-sa` is never defined.
- Ingress routes to `frontend-service`/`lims-service`/`process-control-service` —
  none exist; production overlay patches nonexistent deployments.
- Image refs `ghcr.io/spectra-lab/*` match nothing CI/CD builds.
**Do:** fix analysis (env name, port, probe→`/health` or add `/ready`, SA);
author Deployments/Services for lims, process_control, web, redis; align image
paths with the CD registry path; replace `CHANGE_ME` secretGenerator literals
with the sealed-secrets templates flow. **Accept:** `kustomize build` both
overlays cleanly; a kind/minikube smoke deploy passes probes.

### 5.3 CD rebuild (Phase 8.3)
Replace `cd.yml`: on tag `v*` → build+push **all four** images (analysis, lims,
process_control — underscore path! — and web) to
`ghcr.io/<owner>/<repo>/<svc>` with sha+semver tags, generate SBOM + trivy scan,
then `gh release create` with changelog (drop `actions/create-release@v1`).
Keep k8s deploy jobs behind explicit GitHub Environments with required reviewers;
they no-op until 5.2 lands and secrets exist. Delete the `.example.com` smoke
curls.

### 5.4 Observability: make the alerts real
The plumbing is real (all 3 services expose `/metrics`; Prometheus scrape targets
correct) but most alert rules query metrics **nothing emits**:
`spectra_http_requests_total` / `…duration_seconds` are declared but never
incremented (`shared/observability/metrics.py:47-58` — instrumentator emits its
own names), so **HighErrorRate / HighRequestLatency can never fire**; same for
`spectra_db_pool_saturation` (DatabasePoolNearExhaustion) and
`spectra_celery_task_duration_seconds` (worker registry is never scraped →
CeleryHighFailureRate dead). Only `spectra_spc_alerts_total` is real.
**Do:** rewrite alerts/dashboards to the instrumentator + celery-exporter metric
names (cheaper) or populate the custom metrics via instrumentator hooks; point
Alertmanager at a real receiver (currently `httpbin.org/post`).
**Also:** persist ion/rtp telemetry/artifacts to MinIO via
`shared/storage/object_store.py` instead of `file:///tmp/spectra/*`
(`ion_tasks.py:40-46,168-224`, `rtp_tasks.py:40-214`, `websocket.py:133`) —
ephemeral, node-local, unbackuped.

---

## Phase 6 — PRODUCT COMPLETION (the "enhance" list — after the above)

1. **Global search (⌘K)**: a real cross-entity search endpoint (samples, runs,
   recipes, ELN, equipment — org-scoped, ILIKE/tsvector) + command-palette UI
   wired to the header input and a real ⌘K listener.
2. **Notifications**: persist SPC violations, run completions, calibration-due
   events to a `notifications` table; feed the header dropdown (badge = real
   unread count; "mark read" works). The UI shell already exists.
3. **PVD/CMP tool + recipe CRUD**: back the currently-dead New Run / Add Tool /
   Create Recipe buttons with real endpoints + tables (org-scoped + RLS from
   day 1), then wire the forms.
4. **CVD recipes/runs pages** (orphans from 3.4) wired to the existing cvd API;
   Export buttons generate real CSV/PDF via the existing report/object-store
   machinery.
5. **Multilayer ellipsometry** (n/k/thickness regression) upgrade over the
   current two-phase inversion; **CMP** analytics parity items from 1.4.
6. OIDC/Keycloak productionization (the `auth` compose profile exists) if SSO is
   a requirement; RS256 per-service keys replacing the shared HS256 secret.

---

## Definition of DONE (production-ready)

- `npx next build` zero-error; `docker compose up` boots the full stack including
  pc-worker with ALL pages functional against containerized backends.
- Zero anonymous org-data writes; every write role-guarded; RLS on 100% of
  org-scoped tables; seeds refuse production.
- CVD + ion + RTP runs execute end-to-end via workers with durable job state.
- `alembic upgrade head` == ORM metadata (empty autogenerate); one Base.
- CI: all suites gate (analysis, lims, pc, shared, web build, Playwright smoke);
  `CI Status` reflects every job; honest per-service coverage floors.
- k8s overlays build + deploy on a local cluster; CD publishes signed/scanned
  images + GitHub release on tag.
- Alerts fire on real metrics; artifacts/telemetry in object storage; backups
  verified (already good — keep the guardrail green).

# SPECTRA-Lab — Phased Build-to-Production Plan

This document is the master plan for taking SPECTRA-Lab from its current Session-17 state to production deployment. It is organized as **9 phases**, each containing **session prompts** that can be pasted directly into a Claude Code session as the user request.

Each prompt is self-contained: it states the goal, the concrete files involved, the acceptance criteria, and the guardrails. The intent is that any future Claude session can execute one phase-session without needing prior conversation context.

---

## Reality refresh — 2026-05-12 (Phase A5)

The original "Phase 1–6 done" claim was structural-only. A re-audit in 2026-05 found load-bearing items that had landed as stubs. The corrections below override the corresponding entries further down this document. New entries in the original "Ground-Truth Weaknesses Found" list should still be added if discovered.

**Corrections to the original "Ground-Truth Weaknesses" list:**

- Gap #4 (`Base.metadata.create_all` on startup): only partially closed. The startup call in `services/analysis/app/main.py` was removed (Session 3.1) but `Base.metadata.create_all` is still being relied on for ~77 tables that have no `op.create_table` in any alembic migration. Phase A2 brought the 3 PdM tables under alembic; Phase A.next.1 added `organization_id` to 10 drifted tables; the remaining ~64 still need migration coverage (planned: migrations 0011–0014).
- Gap #8 (`process_control` is not in docker-compose): **closed**. Lives in `docker-compose.yml` with healthcheck since Session 2.2.
- Gap #20 (Test suite integration-heavy, no coverage badge): **partially closed**. pytest.ini now enforces a real coverage floor (40%, measured) — Phase A1.2 fixed the test-collection cascade that had been masking this.

**Phase A re-audit findings (not in original list, found 2026-05-11):**

1. `audit_logs` table had zero writers — schema-only feature. **Fixed by Phase A3 (PR #5).**
2. Multi-tenancy was opt-in `.filter(Model.organization_id == ...)`; one missed filter = cross-tenant leak. **Fixed by Phase A4 (PR #6) — Postgres RLS on 27 tables + session GUC.**
3. 35 F821 (undefined-name) Ruff violations were real runtime bugs (HyperparameterTuner / NASSearch / np / wiwnu typos) hidden behind the Ruff ignore list landed in Phase A1.3. **Fixed by Phase A.next.2 (PR #8).**
4. No distributed tracing. **Fixed by Phase A6 (PR #9) — OpenTelemetry across all 3 services + Celery.**
5. Original migration 0006 was broken on a fresh DB (CHECK constraints on tables that didn't exist). **Fixed by Phase A1.1 (PR #1) + Phase A2 (PR #4).**
6. Schema drift: 10 of 27 tenant-scoped tables had `organization_id` in the SQLAlchemy model but no such column in the alembic-created schema. **Fixed by Phase A.next.1 (PR #7) — backfill from parent FKs, add NOT NULL + FK + index.**

**What's still pending after Phase A (in priority order):**

- A7 — Wire the dormant frontend WebSocket hook and `WaferMap.tsx` component (both built but never imported by any page). Tracked in the platform roadmap doc.
- Phase 7.4 — Playwright e2e tests (deferred from the original plan because dependent on A1–A6).
- Phase 8.1 — Real coverage gate (currently 40% measured; aspirational 80% from original plan is the target).
- Phase 8.3 — Re-enable the CD workflow (still `workflow_dispatch` only).
- Phase 9 — Helm charts, staging environment, blue/green, runbooks.
- Orphan-tables campaign — migrations 0011–0014 for the remaining ~64 unmigrated tables (CVD/diffusion/oxidation telemetry, CMP/PVD, process_control telemetry, ML feature store, additional LIMS).

The original 9-phase plan below is preserved as historical context. Where a phase entry conflicts with a Phase A correction above, the Phase A correction is authoritative.

---

## Ground-Truth Weaknesses Found

Before the phases, the specific gaps that drove this plan (verified against the code, not guessed):

1. **LIMS is a stub.** `services/lims/app/main.py:29` — only the auth router is wired. Samples, recipes, SOPs, and ELN routers are commented out: `"Other routers (samples, recipes, sops, eln) are temporarily disabled until database is initialized"`.
2. **Process Control v2 is a skeleton.** `services/process_control/app/api/endpoints.py` contains 20+ `# TODO: Implement database query` / `# TODO: Implement database insert` markers. The "operational" status is misleading — the simulators run, but persistence and most CRUD is unimplemented.
3. **Hardware lifecycle is commented out.** `services/process_control/app/main.py:21,32` — `startup_hardware()` and `shutdown_hardware()` are stubbed.
4. **`Base.metadata.create_all` on startup conflicts with Alembic.** `services/analysis/app/main.py:88` calls `create_all` at boot, which silently bypasses migrations and causes drift. Alembic and create_all should not coexist.
5. **DB port mismatch is hardcoded.** `services/analysis/app/main.py:84` defaults to `localhost:5433`, but compose exposes `5435` and Makefile uses `5433`. New developers will hit this.
6. **CORS is wide open.** `services/lims/app/main.py:21` and `services/process_control/app/main.py:49` use `allow_origins=["*"]`. Analysis is correctly scoped but to dev ports only.
7. **TODOs in production paths.** Hardcoded `material="Si"` in CVD tasks (`cvd_tasks.py:142,148`), unimplemented uncertainty estimation in VM (`model_registry.py:573`), placeholder Deal-Grove calibration (`simulation/routers.py:244,310`).
8. **`process_control` is not in docker-compose.** Service runs locally only — no container, no production deployment path.
9. **Three parallel backend trees.** `services/`, `spectra/modules/{pvd,cmp}`, `src/{backend,drivers}`. Only `services/` is canonical. PVD/CMP imports cross the tree (`services/analysis/app/main.py:42,45`).
10. **Two migration systems.** `alembic/versions/` and `db/` (raw SQL). Source of truth ambiguous.
11. **Two DB ports across config.** Compose: 5435. Makefile: 5433. Code default: 5433.
12. **MinIO, Prometheus, Grafana provisioned but not integrated.** No code reads/writes MinIO. No `/metrics` endpoint exposed by services. No Grafana dashboards in `infra/grafana/dashboards/` are referenced from code.
13. **Celery only handles CVD.** Worker boots `app.tasks.cvd_tasks` exclusively; diffusion/oxidation tasks exist but aren't scheduled.
14. **Doc sprawl.** 11 root-level "complete/final" markdowns + 47 session folders in `docs/sessions/`.
15. **Script sprawl.** 18+ `deploy_session*.sh` scripts in `scripts/` — historical, not operational.
16. **Hardcoded dev secrets.** `JWT_SECRET=dev-secret-change-in-production`, `POSTGRES_PASSWORD=spectra`, `GF_SECURITY_ADMIN_PASSWORD=admin` in compose.
17. **OIDC stub disabled.** `OIDC_ENABLED=false` everywhere, no OIDC code path implemented.
18. **No rate limiting, no request ID middleware, no structured logging.** Standard `logging.basicConfig(level=INFO)` only.
19. **Frontend has no global state library** for 20+ pages — only `AuthContext` and ad-hoc hooks.
20. **Test suite is integration-heavy and session-named.** Hard to know what's currently green vs historical. No coverage badge, no CI matrix visible per service.

---

# Phase Overview

| # | Phase | Sessions | Goal |
|---|---|---|---|
| 1 | Hygiene & Consolidation | 6 | Clean the seams before adding anything; make `docker compose up` work; native dev fallback |
| 2 | LIMS & Process Control completion | 8 | Finish the half-built services (incl. 2.1b/c: JSONB+router-model fixes, 2.2b: PC integration tests) |
| 3 | Data integrity & migrations | 3 | One migration system, no `create_all`, alembic in CI |
| 4 | Auth, security, multi-tenancy | 4 | Real OIDC, scoped CORS, rate limiting, secrets management |
| 5 | Observability | 3 | Structured logs, Prometheus metrics, Grafana dashboards, tracing |
| 6 | Storage & data lifecycle | 3 | MinIO/S3 wired, retention, archival, exports |
| 7 | Frontend hardening | 4 | State management, error boundaries, a11y, e2e tests |
| 8 | Testing, CI/CD, release engineering | 4 | Coverage gates, contract tests, GitHub Actions matrix, image registry |
| 9 | Production deployment | 4 | Helm charts, staging env, blue/green, runbooks, go-live |

Total: **39 sessions** end-to-end. Each session is sized to fit comfortably in a single Claude Code conversation (roughly 1–4 hours of agent work depending on complexity).

---

# Phase 1 — Hygiene & Consolidation

**Why first:** Every later phase touches files. If the layout is in flux, the diffs will be unreadable and reviewers will lose trust. Fix the seams before adding mass.

## Session 1.1 — Archive root-level status markdown sprawl

```
You are working on the SPECTRA-Lab platform at the repository root. The
project has accumulated 11 status/completion markdown files at the repo
root (CVD_INTEGRATION_COMPLETE.md, CVD_INTEGRATION_FINAL.md,
CVD_PLATFORM_COMPLETION_SUMMARY.md, INTEGRATION_COMPLETE.md,
FINAL_INTEGRATION_STATUS.md, SECTION_7_IMPLEMENTATION_STATUS.md,
SYSTEM_STATUS.md, DIFFUSION_DATA_SEEDED.md, API_CONNECTION_FIX.md,
LOCALHOST_ACCESS.md, REPOSITORY_CLEANUP_SUMMARY.md, plus the 51KB
MASTER_IMPLEMENTATION_GUIDE.md and TROUBLESHOOTING.md).

These were per-session deliverables and now read as conflicting status
("complete" / "final" / "complete summary" for the same module).

Goal:
1. Move all of the above EXCEPT README.md and TROUBLESHOOTING.md into
   docs/archive/sessions/. Preserve filenames.
2. Create docs/archive/sessions/INDEX.md with a one-line summary per
   archived file (read each first; the summary should reflect what the
   file actually documents, not just its filename).
3. Update README.md to point to docs/archive/sessions/INDEX.md for
   historical context, and remove any links from README that now point
   to root-level files that have moved.
4. Keep TROUBLESHOOTING.md at the root — it's operational, not historical.
5. Update LOCALHOST_ACCESS.md content into TROUBLESHOOTING.md if any of
   it is still accurate; otherwise archive it too.

Constraints:
- Use `git mv` so history follows.
- Do not delete any file. Only move.
- Do not edit the contents of archived files.

Acceptance:
- `ls *.md` at root returns only README.md and TROUBLESHOOTING.md.
- `docs/archive/sessions/INDEX.md` exists with summaries.
- README links resolve.
```

## Session 1.2 — Consolidate the three backend trees

```
SPECTRA-Lab has three parallel backend code trees:
  - services/ (canonical: analysis, lims, process_control, instruments,
    platform, shared)
  - spectra/modules/ (pvd, cmp — imported into services/analysis via
    sys.path hack at services/analysis/app/main.py:13-14)
  - src/ (backend, drivers — older, possibly unused)

Goal: collapse to a single canonical tree under services/.

Step 1 — investigate src/:
  - Read every top-level file in src/backend/ and src/drivers/.
  - For each module, grep the rest of the repo for imports of it.
  - Produce a table of: module → imported-by → keep/move/delete recommendation.
  - DO NOT delete anything yet. Show me the table and stop for confirmation.

Step 2 — after I confirm, for each "move" item:
  - Move into services/<appropriate-service>/app/<module>.
  - Update imports across the repo.
  - Remove the sys.path insertion at services/analysis/app/main.py:13-14
    if no longer needed.

Step 3 — collapse spectra/modules/{pvd,cmp} into
  services/analysis/app/modules/{pvd,cmp}:
  - Move directories with `git mv`.
  - Update the two imports in services/analysis/app/main.py:42,45
    to `from app.modules.pvd.routers import router as pvd_router` etc.
  - Update services/analysis/app/main.py:80-81 model imports similarly.
  - Verify nothing else imports from `spectra.*` (grep first).
  - Delete the now-empty spectra/ directory.

Step 4 — for "delete" items in src/:
  - Confirm with me one more time before deleting.

Constraints:
- Run the analysis test suite after each move: `pytest tests/ -x`.
- If a move breaks tests, roll back that single move and flag it.
- No behavioral changes — pure relocation and import updates.

Acceptance:
- Repo has only `services/` as backend code root.
- No `sys.path.insert` calls in any main.py.
- All previously-passing tests still pass.
- `git log --follow` works on moved files (used `git mv`).
```

## Session 1.3 — Unify DB ports and remove `create_all`

```
There are three different Postgres host ports in this repo:
  - docker-compose.yml exposes 5435
  - Makefile target `db-up-session17` uses 5433
  - services/analysis/app/main.py:84 defaults DATABASE_URL to localhost:5433

Pick 5435 as the single source of truth (it's already what compose uses).

Tasks:
1. Update Makefile to use 5435 for all dev DB targets. Remove the
   `db-up-session17` target if redundant with `dev-up`; otherwise rename
   to `db-up`.
2. Remove the hardcoded fallback in services/analysis/app/main.py:84.
   The service should require DATABASE_URL and fail fast with a clear
   error if it's missing — no silent default.
3. Audit every Python file for hardcoded `localhost:543[35]` strings
   (use grep). Replace with required env var.
4. Document the canonical local-dev DB connection string in
   TROUBLESHOOTING.md and the README "Quick Start" section.

While you're in services/analysis/app/main.py, also REMOVE the
`init_database` startup hook (lines 69-96). It calls
`Base.metadata.create_all(bind=engine)` which silently creates schema
that bypasses Alembic and causes drift. Migrations are the source of
truth — services should never call `create_all` at boot.

Replace it with a lifespan handler that:
  - Connects to the DB and runs `SELECT 1` to verify reachability.
  - Logs a warning (not an error) and continues if unreachable —
    health checks will fail and Kubernetes will restart the pod.
  - Does NOT create tables.

Acceptance:
- One DB port everywhere: 5435.
- No `create_all` calls anywhere in services/.
- `grep -rn "localhost:543" services/ apps/` returns no hardcoded
  fallbacks (test fixtures excepted).
- Service still starts cleanly with compose.
```

## Session 1.4 — Sweep deploy scripts and Makefile

```
scripts/ contains 18+ files of the form `deploy_session{5..14}.sh` plus
session-specific quick-start scripts. These are historical and clutter
the operational scripts (deploy_production.sh, deploy_complete.sh,
deploy_master.sh).

Tasks:
1. Read deploy_production.sh, deploy_complete.sh, deploy_master.sh and
   confirm at least one of them is actually used. Surface which one.
2. Move all `deploy_session*.sh` and `session*_quick_start.sh` files
   into scripts/archive/.
3. Move all `session*_complete_implementation*.py` into scripts/archive/.
4. In scripts/README.md (create if missing), document the operational
   scripts that remain. Each entry: name, purpose, when to run, who
   runs it.
5. Audit the Makefile (root). It's 18KB / 200+ lines. Identify:
   - Targets referenced nowhere (dead).
   - Targets with conflicting names or duplicated logic.
   - Targets that hardcode the wrong DB port (already fixed in 1.3).
   Reorganize into clearly-labeled sections: Development, Database,
   Testing, Build, Deploy. Remove dead targets. Comment each remaining
   target with one line of intent.

Acceptance:
- scripts/ root has only operational scripts; archived files in
  scripts/archive/.
- scripts/README.md documents what's left.
- Makefile has section headers and no dead targets.
- `make help` (add this target if missing) prints the categorized list.
```

## Session 1.5 — Make `docker compose up` work from a clean checkout

```
Bringing the SPECTRA-Lab stack up from a fresh git clone currently
fails for several independent reasons that were discovered while
trying to smoke-test Sessions 1.1–1.4. None of these were caused by
the hygiene phase; they are pre-existing bugs that block any
verification of Phase 2 onwards. Fix them so future sessions can
actually demonstrate end-to-end behavior.

Concrete blockers (verified 2026-05-01 against commit 71662ae):

1. apps/web/Dockerfile is missing. docker-compose.yml line ~191
   references it (`build: { context: ./apps/web, dockerfile: Dockerfile }`),
   but the file does not exist. The `web` container cannot be built.

2. services/lims/Dockerfile uses repo-root paths but compose sets
   build.context to ./services/lims:
     COPY services/shared /app/services/shared       # path doesn't exist in context
     COPY services/lims/app /app/app                 # path doesn't exist in context
   Build fails immediately with "/services/shared: not found".

3. services/analysis/requirements.txt contains only 9 packages
   (fastapi, uvicorn, sqlalchemy, psycopg, pydantic, dotenv, jose,
   passlib, multipart). The actual analysis code imports numpy,
   scipy, scikit-learn, pandas, h5py, celery, redis,
   prometheus-fastapi-instrumentator, and many others. Container
   starts then crashes on `ModuleNotFoundError: No module named
   'numpy'` before the lifespan handler is reached.

4. Alembic migration chain is broken. Migration 0001 declares
   `revision = '0001'`, but 0002's `down_revision = '20251026_1200_0001'`.
   `alembic upgrade head` raises `KeyError: '20251026_1200_0001'`.
   Even `alembic upgrade 0001` fails because the whole graph is
   loaded and validated up front.

Tasks:

A. Author apps/web/Dockerfile (Next.js 14 multi-stage build).
   Stage 1 (deps): node:20-alpine, copy package*.json, npm ci.
   Stage 2 (builder): copy deps from stage 1, copy source, run
   `npm run build`. Stage 3 (runner): node:20-alpine, copy
   .next/standalone + .next/static + public, expose 3012, CMD
   ["node", "server.js"]. Verify next.config.js has
   `output: 'standalone'`; if missing, add it.

B. Fix services/lims/Dockerfile build context.
   Choose: (a) update docker-compose.yml to set
   build.context: . (repo root) and dockerfile: services/lims/Dockerfile,
   matching the analysis service pattern more loosely; or (b) rewrite
   the Dockerfile to use paths relative to ./services/lims, copying
   ../shared via an explicit relative reference. Option (a) is
   simpler — pick that unless there's a compelling reason. Also
   normalize services/analysis/Dockerfile to use the same convention
   so both services are consistent.

C. Reconcile services/analysis/requirements.txt.
   Run `grep -rhE '^(import|from) [a-z]' services/analysis/app/ |
   awk '{print $2}' | sort -u` to enumerate every imported
   third-party module. Cross-reference against the current
   requirements.txt. Add the missing packages with version pins
   that match what's likely been working in the running
   environment (numpy>=1.24, scipy>=1.10, scikit-learn>=1.3,
   pandas>=2.0, h5py>=3.8, celery>=5.3, redis>=5.0,
   prometheus-fastapi-instrumentator>=6.1). Also consolidate
   any per-feature requirements files into one — services should
   build from a single requirements.txt.

   Same audit for services/lims/requirements.txt and
   services/process_control/requirements.txt.

D. Fix the Alembic migration chain.
   Read every alembic/versions/*.py file. The 0001 file declares
   revision = '0001' but other files reference it as
   '20251026_1200_0001'. Either:
     (i) Edit migration 0001 to declare revision = '20251026_1200_0001'
         to match what later migrations expect, OR
    (ii) Edit migrations 0002-0005 to reference '0001'.
   Option (i) is preferred — the long format is consistent with the
   filename pattern and what 0002-0005 use as their own revision IDs.
   Verify the chain heals: `DATABASE_URL=postgresql+psycopg://...
   alembic history` should print all 5 migrations in order with no
   errors. Phase 3 will revisit alembic more comprehensively, but
   leaving this broken makes 1.5's smoke test impossible.

E. Add `make smoke-test`.
   New Makefile target that:
     1. `docker compose up -d`
     2. Wait for db health (loop on `docker exec spectra-db pg_isready`).
     3. Run migrations: `make migrate`.
     4. Curl every service's /health endpoint:
        - http://localhost:8001/health (analysis)
        - http://localhost:8002/health (lims)
        - http://localhost:3012/ (web — just check 200)
        - (skip process_control until 2.2 puts it in compose)
     5. If any check fails, dump that container's last 50 log lines
        and exit 1.
     6. On success, print a summary table of service URLs and exit 0.
   Tear-down (compose down) is the user's job — keeping the stack
   up after smoke is useful for further investigation.

F. Document any limitations.
   If process_control still isn't in compose (Session 2.2 owns
   that), TROUBLESHOOTING.md should explicitly call out that
   `make smoke-test` doesn't cover it yet.

Constraints:
- Do not pin Python dependencies to versions you can't confirm work.
  Test the build before committing — `docker compose build analysis`
  should succeed.
- The web Dockerfile should produce a production-equivalent build
  even though it's also used in dev. Don't ship `npm run dev` as the
  prod CMD.
- Don't create new tables, models, or endpoints. This session is
  build-and-bring-up only.
- If you encounter a new pre-existing bug while testing (e.g., a
  service crashes on startup for a different reason than items 1-4),
  document it as a new follow-up rather than expanding scope.

Acceptance:
- A fresh checkout + `make smoke-test` succeeds end-to-end (or
  fails only on process_control which is documented as out of scope).
- All four services boot and respond to /health.
- The DB is migrated through revision 0005 cleanly.
- The frontend at http://localhost:3012/ renders something (login
  page or dashboard) without 500 errors.
- The new make target is committed; output of a successful run is
  pasted into the commit message body so reviewers know what to
  expect.

Estimated commits: 3-4.
  1. Web Dockerfile + lims Dockerfile fix
  2. Requirements reconciliation across the three services
  3. Alembic chain repair
  4. make smoke-test target + TROUBLESHOOTING update
```

## Session 1.6 — Native dev environment as Docker fallback

```
On 2026-05-02 the user lost ~2 hours when Docker Desktop wedged on
stuck OS-update snapshots that filled the disk and made the daemon
unresponsive. The disk-pressure root cause was unrelated to Docker,
but Docker Desktop's behavior under disk pressure (mnt1 mount stuck,
unkillable docker rm processes, build-cache I/O errors) made it much
worse. Having a native dev path ready would have been a 30-second
ejection seat instead of a 2-hour debugging session.

GOAL: Build a native (non-Docker) dev environment that's 100%
ready to use as Plan B. NOT a Docker replacement. Docker stays as
the primary path for parity with production deployment.

Both paths must work side-by-side. Switching is just choosing a
different make target.

Tasks:

1. Brewfile at the repo root capturing native dependencies:
     - postgresql@15
     - redis
     - python@3.11
     - node@20
     - colima           # optional: lighter alternative to Docker Desktop
     - docker, docker-compose
     - uv               # fast pip+venv replacement

   Document `brew bundle install` as the one-time setup.

2. New Makefile section "Native development (Docker fallback)" with
   targets:
     - dev-native-up: brew services start postgresql@15 redis;
       create 'spectra' DB if missing; run alembic upgrade head
       (against postgres on port 5432, NOT 5435)
     - dev-native-down: brew services stop postgresql@15 redis
     - dev-native-status: print which services are running natively
     - venv-analysis, venv-lims, venv-process_control:
       create per-service .venv-<svc>/ using uv (each service has
       conflicting deps — analysis pins starlette<0.28; can't share)
     - serve-analysis, serve-lims, serve-process_control:
       activate the right venv and run uvicorn against the native
       postgres on localhost:5432 (NOT 5435)
     - serve-web: cd apps/web && (npm install if needed) && npm run dev:3012

3. New doc: docs/dev-native.md
     - "When to use" — Docker is primary; use native when Docker is
       broken or for fast iteration on a single service
     - First-time setup (brew bundle install)
     - Port mapping: native uses Postgres 5432 / Redis 6379;
       Docker uses 5435 / 6381 to avoid collision
     - Per-service venv pattern and why each service needs its own
     - Known limitations of native mode:
         * No Celery worker (use Docker if you need background jobs)
         * No MinIO (use Docker if you need object storage)
         * No Prometheus / Grafana (use Docker for observability)
         * No process_control service in compose anyway (Session 2.2)
     - Switching between modes: stop one before starting the other,
       or change DATABASE_URL between 5432 and 5435

4. Update TROUBLESHOOTING.md with a "Docker is broken? Try native"
   section pointing at dev-native.md and the new make targets.

5. Update README.md briefly — one sentence in Quick Start mentioning
   the native fallback, with a link to dev-native.md.

6. Optional but recommended in the same session: document switching
   from Docker Desktop to colima as the daily Docker driver (one
   subsection in dev-native.md). Colima is lighter, faster, and
   doesn't have Docker Desktop's daemon-stuck-on-disk-pressure bug.

Constraints:
- Do NOT remove or change any existing Docker / make smoke-test-build
  flow. Native is a fallback, not a replacement.
- Keep per-service requirements.txt files honest. Don't aggregate
  into one requirements-dev.txt — each service's deps differ
  intentionally.
- Native uses Postgres 5432 / Redis 6379 (Homebrew defaults). Docker
  uses 5435 / 6381 (defined in docker-compose.yml). Document the
  mapping clearly so the user doesn't fight DATABASE_URL between
  modes.

Acceptance:
- Fresh checkout: `brew bundle install` succeeds.
- `make dev-native-up && make serve-analysis` boots the analysis
  service against native postgres on port 5432; /health responds.
- `make dev-native-down` cleanly stops native services.
- `make smoke-test-build` (the Docker path) still works unchanged
  after this session.
- docs/dev-native.md is reachable from README.md and TROUBLESHOOTING.md.

Estimated commits: 2.
  1. Brewfile + Makefile targets + dev-native.md
  2. README + TROUBLESHOOTING updates linking to dev-native.md
```

---

# Phase 2 — Finish Half-Built Services

The platform claims completeness but two of the three core services are
materially incomplete.

## Session 2.1 — LIMS: enable samples, recipes, SOPs, ELN routers

```
services/lims/app/main.py:29 has this comment:

  "Other routers (samples, recipes, sops, eln) are temporarily disabled
  until database is initialized"

That blocker is no longer real (DB has been running since Session 1).
The routers exist but are not wired in.

Tasks:
1. Locate the four routers: services/lims/app/api/{samples,recipes,sops,eln}.py
   (or similar — find them).
2. For each router, read the file and verify the endpoints have working
   implementations (not just stubs that return mock data). Where you
   find stubs, list them; do not skip them silently.
3. Wire all four routers into services/lims/app/main.py with prefix
   `/api/{samples,recipes,sops,eln}`.
4. Update the root endpoint's `endpoints` list in main.py to reflect
   reality.
5. For each router, write at least one happy-path integration test in
   tests/integration/lims/. The test should:
     - Spin up an in-memory or test DB.
     - Hit the endpoint with a valid auth token.
     - Assert the expected response shape and HTTP status.
6. If any router is still genuinely a stub, do not pretend it works.
   Mark it with a clear `@router.get("...", deprecated=True)` and a
   docstring saying so, and open a follow-up TODO at the top of this
   prompt's output.

Acceptance:
- LIMS service exposes /api/samples, /api/recipes, /api/sops, /api/eln.
- The "Database-dependent endpoints temporarily disabled" comment is
  gone from main.py.
- At least 4 new integration tests pass.
- Output a list of any endpoints that are still stubbed.
```

## Session 2.1b — Fix the JSONB-vs-SQLite test fixture

```
Discovered while running the LIMS integration tests in Session 2.1:
services/shared/tests/conftest.py:db_engine creates an in-memory
SQLite engine and runs Base.metadata.create_all(engine), but the shared
models use postgresql.JSONB extensively (Organization.settings,
Sample.extra_metadata, Run.parameters, Telemetry blobs, ELNEntry tags,
etc.). SQLite has no JSONB type, so create_all blows up:

    sqlalchemy.exc.CompileError: column 'settings': Compiler
    SQLiteTypeCompiler can't render element of type JSONB

This breaks every test under services/shared/tests/ (~59 tests across
test_auth.py, test_calibration.py, test_guards.py) and the 10 LIMS
integration tests added in 2.1. None of those tests have ever been
runnable end-to-end against the existing fixture.

Pick one of two approaches:

Option A (preferred for speed) — JSONB-as-JSON type decorator:
  - Create services/shared/db/types.py with a JSONBCompat type that
    behaves as postgresql.JSONB on Postgres and falls back to JSON on
    SQLite via a TypeDecorator with `with_variant`.
  - Replace `from sqlalchemy.dialects.postgresql import JSONB` in
    services/shared/db/models.py with this compat type.
  - Same in services/analysis/app/models/* if any of them import JSONB
    directly (audit first).
  - Verify Base.metadata.create_all against SQLite succeeds.
  - Remove the pytest.mark.skip from
    services/lims/tests/integration/test_lims_routers.py and confirm
    all 10 tests pass.
  - Run the full pytest suite — coverage should jump significantly
    because services/shared/tests/ tests now actually execute.

Option B (cleaner long-term) — testcontainers/Postgres for tests:
  - Add testcontainers-postgres to dev dependencies.
  - Update conftest.py:db_engine to spin up a real Postgres container
    per test session (not per test).
  - Faster than rebuilding the schema each test, but requires Docker
    on the test runner.
  - Strictly better fidelity (catches Postgres-specific bugs SQLite
    would miss) but adds Docker as a hard dependency for `pytest`.

Recommendation: Option A. It's a 1-2 hour change, doesn't add a
dependency on Docker for unit tests, and unblocks 70+ tests
immediately. Option B is a candidate for Phase 8 when CI matures.

Acceptance:
- services/shared/tests/test_auth.py and test_calibration.py and
  test_guards.py all run (the ones that were valid before) without
  CompileError.
- services/lims/tests/integration/test_lims_routers.py runs with
  the skip marker removed; all 10 tests pass.
- A meaningful chunk of services/shared/db/models.py shows up in
  coverage (currently 94% by inspection but ~0% executed by tests).
```

## Session 2.1c — Reconcile LIMS routers with shared DB models

```
Discovered while running the LIMS integration tests in Session 2.1b
(after the JSONB-vs-SQLite fixture was unblocked). Five of ten tests
xfail because the routers wired in Session 2.1 (samples, recipes,
sops, eln) reference fields that don't exist on the shared DB models
in services/shared/db/models.py. The routers were authored against a
different schema than what's actually in the DB.

Concrete mismatches (all in services/shared/db/models.py vs the
matching router):

  Recipe (model line 316):
    Router uses:  method, description, parameters, status=PENDING_APPROVAL
    Model has:    params; status enum = {DRAFT, APPROVED, RETIRED}
                  (no PENDING_APPROVAL state, no method/description)

  RecipeApproval (model line 339):
    Router uses:  state, approver_role, approved_at
    Model has:    state, comment, signed_at, signature_blob_uri
                  (no approver_role denormalization, no approved_at —
                   uses signed_at instead)

  ELNEntry (model line 439):
    Router uses:  tags, linked_runs, linked_samples, is_signed
    Model has:    linked_entities (single JSON column), signed
                  (different naming + structure)

  Signature (model line 460):
    Router uses:  signature_hash, content_hash
    Model has:    method, signature_blob_uri
                  (router treats signature as content-hash + sig-hash;
                   model treats it as method-name + blob-pointer)

  Sample (router writes lots of fields; model is largely compatible
  but the test that exercises Sample passed in 2.1b — only 5 of 10
  xfail. No drift here.)

  SOP (router and model match — SOP test passes in 2.1b.)

Decision needed at the start of this session: bend the router to fit
the model, or bend the model to fit the router?

Considerations:
  - The current models in services/shared/db/models.py are what
    Alembic migrations 0001-0005 produce. Changing them means a new
    migration AND fixing migration drift (Phase 3 / Session 3.1
    territory).
  - The routers were authored speculatively. seed_demo.py and the
    frontend (apps/web) may have been authored against either schema —
    audit those before deciding.
  - PENDING_APPROVAL status is a real LIMS concept — the model's
    {DRAFT, APPROVED, RETIRED} is too thin. Adding it is real work.
  - Router-side "tags + linked_runs + linked_samples" as separate
    JSON columns vs model's single "linked_entities" is genuinely
    cleaner UX on the router side, but the model is more flexible.

Tasks:
  1. Audit seed_demo.py and the frontend's API calls (apps/web/src) to
     determine which schema is actually depended on in production.
  2. Pick a direction (with the user). Document the decision in
     services/lims/MIGRATION_NOTES.md or similar.
  3. If the router bends to the model:
       - Rewrite recipe Pydantic schemas to use `params` not
         `parameters`; remove `method`/`description`; remove
         `PENDING_APPROVAL` status (use `DRAFT` + state on
         RecipeApproval instead).
       - Rewrite ELN router to use `linked_entities` and `signed`
         instead of separate `tags`/`linked_runs`/`linked_samples`/`is_signed`.
       - Rewrite Signature schema to use `method` + `signature_blob_uri`.
  4. If the model bends to the router:
       - Add `Recipe.method`, `Recipe.description` columns + Alembic
         migration.
       - Add `RecipeStatus.PENDING_APPROVAL`.
       - Add `RecipeApproval.approver_role`, `RecipeApproval.approved_at`.
       - Refactor `ELNEntry.linked_entities` into separate `tags`,
         `linked_runs`, `linked_samples` columns OR keep linked_entities
         and have the router parse it into the three fields.
       - Add `Signature.signature_hash`, `Signature.content_hash`.
       - All require Alembic migrations and depend on Session 3.1
         being clean.
  5. Remove the @xfail_schema markers from
     services/lims/tests/integration/test_lims_routers.py. All 10 tests
     should pass.
  6. Re-run services/shared/tests/test_guards.py and friends — many of
     the 20 failures from 2.1b's run will share root causes; some may
     resolve here.

Acceptance:
- All 10 tests in test_lims_routers.py pass without xfail.
- A docs/architecture/lims_schema_decision.md (or similar) records
  the direction chosen.
- If model changes were made, an alembic migration captures them.
```

## Session 2.2 — Process Control: implement the 20+ TODO endpoints

```
services/process_control/app/api/endpoints.py contains roughly 20-25
endpoints that are implemented as stubs returning mock data, marked with
TODO comments such as:

  - "TODO: Implement database query"
  - "TODO: Implement database insert and WebSocket broadcast"
  - "TODO: Initialize hardware/simulator"
  - "TODO: Stop hardware/simulator"
  - "TODO: Implement SPC calculation and rule checking"
  - "TODO: Load model and make prediction"

Read the entire file first.

For each TODO endpoint, implement the real behavior:
  - Database queries and inserts using the SQLAlchemy session pattern
    already used in services/analysis/.
  - WebSocket broadcasts via the existing connection manager in
    services/process_control/app/routers/websocket.py.
  - Hardware/simulator hooks: connect to the simulator classes that
    already exist (find them — likely under app/hardware/ or
    app/simulators/). If the connection point doesn't exist, create
    a thin facade.
  - SPC calculations: reuse the SPC engine from
    services/analysis/app/routers/spc.py — do NOT duplicate logic.
    Refactor the SPC engine into services/shared/ if needed.

Constraints:
- Do not implement features that aren't in the TODO. No scope creep.
- Every endpoint must have at least one integration test in
  tests/integration/process_control/.
- All endpoints must enforce RBAC using the existing auth.py role
  decorators. Match the role to the action sensitivity (e.g. only
  Engineer+ can start a run).
- Use structured logging with run_id and user_id in every log line.

Also: services/process_control/app/main.py:21,32 has commented-out
`startup_hardware()` and `shutdown_hardware()` calls. Implement these:
  - On startup: read SIMULATION_MODE env var. If "true", initialize
    simulators. If "false", attempt real hardware init and fail fast
    on error.
  - On shutdown: cleanly disconnect from each tool/simulator.

Acceptance:
- Zero "TODO: Implement" comments remain in endpoints.py.
- A run can be created → telemetry streamed via WebSocket → completed
  → results queryable, end-to-end, in a test.
- SIMULATION_MODE=true is the default for local dev.
- process_control service is added to docker-compose.yml on port 8003
  with the same env-var pattern as analysis/lims.
```

## Session 2.2b — Process Control integration tests

```
Discovered while wiring 2.2: services/process_control has zero
integration tests for the routes it exposes (the existing
tests/soak_tests/* are HIL-based long-running tests, not API tests).
The 2.2 acceptance criterion "A run can be created → telemetry streamed
via WebSocket → completed → results queryable, end-to-end, in a test"
was not met because writing such a test against the shared-DB JSONB
fixture from Session 2.1b runs into the same RBAC fixture issues that
2.1c partially addressed.

Tasks:
  1. Author a process_control conftest.py that re-uses the shared
     conftest's db_session + StaticPool fixture pattern from
     services/shared/tests/conftest.py.
  2. Add a TestClient fixture for the process_control FastAPI app,
     overriding get_db with the test session.
  3. Auth: process_control uses its own JWT validator
     (services/process_control/app/auth.py) rather than the shared
     one in services/shared/auth/. Either:
       a. Generate test tokens with the PC service's secret, or
       b. Refactor PC auth to delegate to services/shared/auth like
          LIMS does (cleaner long-term; pulls in Phase 4 work).
     Recommendation: (a) for 2.2b; (b) lands in Phase 4 / Session 4.1.
  4. Write happy-path integration tests covering:
       - SPC: POST /series, POST /series/{id}/points (verify alert
         creation when value crosses control limit), POST
         /alerts/{id}/acknowledge.
       - VM: POST /feature-sets, POST /models/{id}/deploy, POST
         /models/{id}/predict (verify 409 when undeployed,
         deferred-Phase-6 note in body when deployed).
       - Ion (modern router): POST /api/ion/runs (mock the Celery
         task), GET /api/ion/runs/{id}.
       - RTP (modern router): same shape.
       - Jobs: GET /api/jobs (no jobs initially), POST
         /api/jobs/{id}/cancel.
  5. End-to-end "ion run lifecycle" test: create run → mock telemetry
     events → expect job state transitions in JobStore → finalize.
     This satisfies the acceptance criterion that 2.2 punted on.
  6. Mark all of these with @pytest.mark.integration.

Constraints:
  - Use SIMULATION_MODE=true throughout. No HIL boot.
  - Don't add Celery to the test stack. Stub the celery task entry
    points with monkeypatch — testing Celery wiring is for Phase 5.
  - Keep tests under services/process_control/tests/integration/
    (mirror the LIMS layout from 2.1).

Acceptance:
  - At least 8 happy-path tests pass against the SQLite test DB.
  - The "run lifecycle" e2e test passes (with Celery mocked).
  - Coverage for services/process_control/app/api/endpoints.py >= 70%.
```

## Session 2.3 — CVD/Diffusion/Oxidation: clear hardcoded values

```
The Celery tasks for CVD, Diffusion, and Oxidation contain hardcoded
process parameters that should come from the recipe:

  - services/analysis/app/tasks/cvd_tasks.py:142 — material="Si"
  - services/analysis/app/tasks/cvd_tasks.py:148 — material="SiO2"
  - services/analysis/app/tasks/cvd_tasks.py:686 — recipe loading TODO
  - services/analysis/app/tasks/oxidation_tasks.py:75 — Deal-Grove TODO
  - services/analysis/app/tasks/oxidation_tasks.py:126 — result processing TODO
  - services/analysis/app/tasks/diffusion_tasks.py:75 — furnace control TODO
  - services/analysis/app/tasks/diffusion_tasks.py:126 — result processing TODO
  - services/analysis/app/api/v1/simulation/routers.py:244,310 — simulation calls TODO
  - services/analysis/app/ml/vm/model_registry.py:573 — uncertainty TODO

Tasks:
1. For each TODO, read 30 lines of context above and below.
2. Implement the real behavior:
   - Load recipe from DB by recipe_id, pull material/parameters from it.
   - Wire Deal-Grove model from existing physics module (find it under
     services/analysis/app/physics/ or similar).
   - Implement uncertainty estimation in VM using the same pattern as
     the existing scikit-learn model wrappers (likely
     `model.predict(X, return_std=True)` for Gaussian processes, or
     bootstrap for tree models).
3. Add unit tests for each newly-implemented function. Physics tests
   should validate against analytical solutions where possible (e.g.
   Deal-Grove dry oxidation at 1000°C should match published values
   to within 5%).

Constraints:
- If you cannot find a physics module to wire to, STOP and ask. Do
  not implement physics from scratch in a task file.
- All recipe parameters must be validated (units, ranges) before use
  — bad recipes should fail at task start, not produce garbage results.

Acceptance:
- Zero "TODO: Get from recipe" comments remain in tasks/.
- Zero "TODO: Replace with actual" comments remain in
  simulation/routers.py.
- Physics tests pass for at least: CVD growth rate, Deal-Grove
  oxidation, diffusion concentration profile.
```

## Session 2.4 — Wire diffusion/oxidation Celery workers

```
Currently celery-worker in docker-compose.yml runs only:
  celery -A app.tasks.cvd_tasks worker --loglevel=info --concurrency=4

But services/analysis/app/tasks/ also contains diffusion_tasks.py and
oxidation_tasks.py.

Tasks:
1. Create services/analysis/app/tasks/__init__.py that imports and
   registers all task modules with a single Celery app. Pattern:
     celery_app = Celery("analysis", broker=..., backend=...)
     celery_app.autodiscover_tasks(["app.tasks.cvd_tasks",
                                     "app.tasks.diffusion_tasks",
                                     "app.tasks.oxidation_tasks"])
2. Update docker-compose.yml celery-worker command to:
     celery -A app.tasks worker --loglevel=info --concurrency=4
   (or use `--queues=cvd,diffusion,oxidation` with three workers if
   isolation is desired — recommend three workers for production but
   one for dev).
3. Update celery-beat similarly.
4. Add Flower dashboards configuration (a JSON file in
   infra/grafana/dashboards/) that shows queue depth and task throughput
   per module.

Acceptance:
- A diffusion task triggered via the API runs to completion in the
  worker logs.
- An oxidation task triggered via the API runs to completion.
- Flower at :5555 shows task names from all three modules.
```

## Session 2.5 — Handle the `instruments` and `platform` services

```
services/instruments/ and services/platform/ exist as Python packages
but are not in docker-compose, not documented, and not wired to any
router I can find.

Tasks:
1. For each service:
   a. Read every Python file in it.
   b. Determine: is this a service that should be running (has main.py,
      routers, etc.) or is it a shared library?
   c. If it's a runnable service, add it to docker-compose with a
      sensible port (8004, 8005). Add a Dockerfile if missing.
   d. If it's a shared library, move it under services/shared/.
   e. If it's dead code, list it and ask before deleting.
2. Update the API client at apps/web/src/lib/api-client.ts to point to
   the new service(s) if applicable.

Acceptance:
- Every directory under services/ either has a main.py and a
  Dockerfile and is in docker-compose, or it lives under services/shared/.
- No orphan service directories.
```

---

# Phase 3 — Data Integrity & Migrations

## Session 3.1 — One migration system, alembic only

```
Two structural problems with migrations need to be addressed in this
session:

  (A) Migration content drift discovered during Session 1.5 smoke-test.
      Migration 0002 (process_control_tables) tries to add ~18 columns
      to spc_series, spc_points, and spc_alerts, but migration 0001
      (initial_schema) already creates most of those columns.
      `alembic upgrade head` against a fresh DB fails on:
        psycopg.errors.DuplicateColumn: column "chart_type" of
        relation "spc_series" already exists
      because 0001 line 395 creates spc_series.chart_type as
      VARCHAR(50) and 0002 line 25 then tries to add it again as
      VARCHAR(20) with a server_default.

      Likely root cause: when the analysis service used to call
      Base.metadata.create_all() on startup (removed in Session 1.3),
      the live schema got ahead of where alembic thought it was. Each
      session author wrote migrations for "what we still need to add"
      from their perspective, not "what changed since the last
      migration."

  (B) Two migration systems coexist:
        - alembic/versions/ — 5 Python migration files, the modern path
        - db/ — raw SQL, parallel migrations

Tasks:

PART 1 — Fix migration content drift (must precede everything else
in this session, and also unblocks `make smoke-test`):

  1. Stand up a fresh empty Postgres (e.g., `make db-reset`).
  2. Run `alembic upgrade <each_revision>` one revision at a time.
     Capture exactly which DDL operation fails. Build a complete list
     of every (table, column) where 0002+ tries to add something that
     0001 (or an earlier migration) already created.
  3. For each conflict, resolve in the migration files:
     - If the later migration's column type differs from the earlier
       one (e.g., VARCHAR(20) vs VARCHAR(50)), the later migration
       should `op.alter_column` instead of `op.add_column`. Pick the
       semantically correct type (usually the more recent one).
     - If the type is the same, simply delete the duplicate add_column.
     - For server_default mismatches, use alter_column to set the
       default explicitly.
     - Document each resolution in the migration's docstring so the
       next reviewer understands the intent.
  4. Verify: against a fresh empty DB, `alembic upgrade head` runs
     to completion with no errors.
  5. Also verify: against a DB that's already at head, `alembic
     downgrade base && alembic upgrade head` round-trips cleanly.
  6. After this is done, `make smoke-test` (the full target with
     migrations) should pass. Run it as final verification.

PART 2 — Reconcile alembic/ vs db/:

  7. Read every file under db/. Compare against alembic/versions/. Are
     they:
       a) Equivalent (just different formats)?
       b) Divergent (one has changes the other doesn't)?
       c) db/ is older and should be deleted?
  8. Produce a diff report. STOP and show me before any destructive action.
  9. After confirmation:
     - If equivalent: delete db/ and document in CHANGELOG.md.
     - If divergent: generate a new alembic migration that captures any
       schema in db/ that's missing from alembic, then delete db/.
  10. Add a CI check that fails the build if anyone adds a file to db/
      in the future.

PART 3 — Tooling polish:

  11. Add `make migrate-down` (rollback last migration) — `make migrate`
      already exists from Session 1.4.
  12. Add an autogeneration helper: `make migration name=<desc>` that
      runs `alembic revision --autogenerate -m "<desc>"`.

Constraints:
- Do not fix migration drift by squashing 0001-0005 into a single new
  migration. That loses history and breaks any environment already
  running an older revision. Fix in place.
- If you discover that no environment ever ran 0002+ as standalone
  alembic migrations (i.e., everything used create_all), confirm with
  me before treating any migration as "rewrite-safe." Even then,
  prefer in-place fixes over rewrites.

Acceptance:
- `alembic upgrade head` against a fresh DB succeeds.
- `alembic downgrade base && alembic upgrade head` round-trips cleanly.
- `make smoke-test` (the full target) passes.
- db/ is gone or empty.
- CI rejects PRs that add files to db/.
- `make migrate-down` and `make migration` work.
```

## Session 3.2 — Alembic in CI and on container boot

```
Migrations should run automatically in two places:
  1. CI: every PR that touches schema must run `alembic upgrade head`
     against a fresh DB and pass tests.
  2. Service boot in production: a one-shot init container that runs
     `alembic upgrade head` BEFORE the app container starts.

Tasks:
1. Add a `migrate` job to .github/workflows/ci.yml that:
   - Spins up Postgres in a service container.
   - Installs requirements.
   - Runs `alembic upgrade head`.
   - Captures the resulting schema (`pg_dump --schema-only`) as an
     artifact.
2. Create a Dockerfile.migrate or reuse the analysis Dockerfile with a
   different command. The image should run `alembic upgrade head` and
   exit 0 on success, nonzero on failure.
3. Add an init container to the analysis k8s Deployment in
   k8s/base/analysis-deployment.yaml that runs the migrate image before
   the main container.
4. Document this flow in docs/deployment/MIGRATIONS.md.

Acceptance:
- CI fails on a deliberately-broken migration.
- A fresh k8s deploy applies migrations before the app starts.
- Rollback procedure is documented.
```

## Session 3.3 — Schema audit and constraint review

```
Models likely lack constraints that production needs. Audit
services/shared/db/models.py and all services/*/app/models/*.py.

For each table:
1. Are foreign keys ON DELETE behaviors explicit? (cascade vs restrict)
2. Are there NOT NULL constraints on every column that should never be
   null?
3. Are there CHECK constraints for enums-as-strings (status fields)?
4. Are timestamps timezone-aware (TIMESTAMP WITH TIME ZONE, not naive)?
5. Are there indexes on every foreign key and on common query columns?
6. Are JSONB columns appropriate, or should they be normalized?
7. Are UUID PKs using `gen_random_uuid()` server-side, or generated in
   Python?

Produce an audit report as docs/architecture/SCHEMA_AUDIT.md with one
row per table and one column per check. For every "no" answer, propose
a fix.

After review with me, generate a single Alembic migration
(0006_schema_hardening.py) that applies the agreed fixes.

Acceptance:
- SCHEMA_AUDIT.md exists with full coverage.
- One new migration applies the fixes cleanly to a copy of the dev DB.
- No data loss.
```

---

# Phase 4 — Auth, Security, Multi-Tenancy

## Session 4.1 — Real OIDC with role mapping

```
OIDC_ENABLED=false everywhere; no OIDC code is implemented. Production
deployment will need SSO integration (Okta, Auth0, Azure AD, Google
Workspace, or Keycloak — confirm which with me before starting).

Tasks:
1. Decide the IdP. Default to Keycloak for self-hosted; otherwise the
   user's choice.
2. Add `python-jose[cryptography]` (already present) + `authlib` for
   OIDC discovery. Add to services/shared/requirements.txt.
3. Implement OIDC in services/shared/auth/oidc.py:
   - Discovery via .well-known/openid-configuration.
   - JWT validation against the IdP's JWKS (with key caching).
   - Claim extraction → User upsert in DB with role mapping from a
     configurable groups-to-roles dictionary.
4. Add /auth/login (redirects to IdP), /auth/callback (handles code
   exchange), /auth/logout endpoints to each service that needs them
   (probably just analysis and lims; process_control should accept
   bearer tokens only).
5. Keep the existing JWT/local login as a fallback for dev when
   OIDC_ENABLED=false. This is the dev mode; production must run with
   OIDC_ENABLED=true.
6. Add a CI check that production env files have OIDC_ENABLED=true.
7. Update docs/deployment/AUTH.md with the IdP setup steps.

Acceptance:
- `OIDC_ENABLED=true` against a Keycloak (or chosen IdP) test instance
  works end-to-end: login, role mapping, protected endpoint access,
  token refresh.
- Existing tests still pass with OIDC_ENABLED=false (dev mode).
```

## Session 4.2 — Lock down CORS, add rate limiting, request IDs

```
Three issues:
  1. services/lims/app/main.py:21 has allow_origins=["*"]
  2. services/process_control/app/main.py:49 has allow_origins=["*"]
  3. No rate limiting on any service
  4. No request-ID middleware for log correlation

Tasks:
1. Replace wildcard CORS with an env-var-driven allowlist:
     ALLOWED_ORIGINS=https://app.example.com,https://admin.example.com
   Default in dev: localhost:3000-3012 only.
   Apply uniformly to all FastAPI services.
2. Add slowapi (or starlette-limiter) for rate limiting.
   - Per-IP limits on /auth/login (5/min) and /auth/callback (10/min).
   - Per-user limits on heavy endpoints (training jobs, exports): 10/min.
   - Global default: 1000/min per IP.
3. Add a request-ID middleware that:
   - Reads X-Request-ID header if present, else generates a UUID.
   - Adds it to the response header.
   - Binds it to the logging context (use structlog or contextvars).
4. Refactor all services to use structlog with JSON output in production
   and human-readable in dev (LOG_FORMAT env var).

Acceptance:
- A request without origin in allowlist is rejected with CORS error.
- 6 rapid logins from the same IP get a 429.
- Every log line includes request_id, user_id (if authenticated),
  service, and module.
- Logs are valid JSON in production mode.
```

## Session 4.3 — Multi-tenancy guards everywhere

```
The auth model has organizations and a multi-tenant claim, but I have
not verified that every endpoint enforces it. A user from org A must
not be able to read or write data belonging to org B.

Tasks:
1. Audit every router under services/*/app/routers/. For each endpoint
   that returns data filtered by org, confirm:
   - The org_id comes from the authenticated user's token, NOT from a
     query parameter or request body.
   - SQL queries filter on org_id.
   - 404 (not 403) is returned when an entity exists but belongs to
     another org (don't leak existence).
2. Build a fixture in tests/integration/test_multitenancy.py that:
   - Creates two orgs and a user in each.
   - For every endpoint that reads or writes a resource, attempts
     cross-org access and asserts 404.
3. Where you find violations, fix them.

Acceptance:
- The cross-org test passes for every router.
- A documented list of any endpoints that are intentionally global
  (e.g. system health) is in docs/architecture/MULTITENANCY.md.
```

## Session 4.4 — Secrets management

```
docker-compose.yml has hardcoded dev credentials:
  POSTGRES_PASSWORD: spectra
  JWT_SECRET=dev-secret-change-in-production
  GF_SECURITY_ADMIN_PASSWORD=admin
  MINIO_ROOT_PASSWORD=spectra123

These must never reach prod. Tasks:

1. Move all secrets to .env.example (template) and .env (gitignored).
2. Confirm .env is in .gitignore. Add a pre-commit hook (use
   `detect-secrets` or `gitleaks`) that blocks commits containing
   secret-looking strings.
3. For Kubernetes, add Sealed Secrets or External Secrets Operator
   manifests under k8s/base/secrets/. Document the chosen approach in
   docs/deployment/SECRETS.md.
4. Add a CI check that fails if any non-test file contains the literal
   strings "dev-secret-change-in-production" or "spectra123" or
   similar known-bad values.

Acceptance:
- `git grep "dev-secret-change-in-production"` returns nothing in code
  or compose files (only in docs/.env.example as an example).
- pre-commit blocks a deliberate secret-paste.
- k8s/base/secrets/ has the chosen pattern documented.
```

---

# Phase 5 — Observability

## Session 5.1 — Structured logs

```
Currently every service does `logging.basicConfig(level=INFO)` and that
is it.

Tasks:
1. Standardize on structlog across all Python services. Add to
   services/shared/logging.py:
   - JSON output in production (LOG_FORMAT=json).
   - Pretty-printed in dev (LOG_FORMAT=console).
   - Auto-binding of request_id, user_id, org_id, service, module.
   - Correlation with Celery tasks via task_id and run_id.
2. Replace every `logger = logging.getLogger(__name__)` with
   `logger = structlog.get_logger()`.
3. Replace every `logger.info(f"...")` with structured calls:
     logger.info("recipe_approved", recipe_id=str(r.id), approver=user.id)
4. Add a CI rule (a custom flake8 plugin or simple grep) that fails if
   anyone uses f-string log messages in service code.

Acceptance:
- One curl request produces logs in every traversed service that all
  share the same request_id.
- Logs are valid JSON in prod mode and grep-able by request_id.
```

## Session 5.2 — Prometheus metrics on every service

```
infra/prometheus/prometheus.yml exists, the Prometheus container runs,
but no Python service exposes /metrics.

Tasks:
1. Add `prometheus-fastapi-instrumentator` to each service.
2. Wire `/metrics` on each service:
     Instrumentator().instrument(app).expose(app)
3. Add custom metrics for:
   - CVD/Diffusion/Oxidation/PVD/CMP run counts by status (counter).
   - Run durations by tool (histogram).
   - SPC alerts triggered (counter, by rule).
   - Celery task latency (histogram, by task name).
   - WebSocket active connections (gauge).
   - DB pool saturation (gauge).
4. Update infra/prometheus/prometheus.yml to scrape every service.
5. Add scrape configuration for celery-exporter (separate container).

Acceptance:
- Prometheus targets page shows all services UP.
- A test run increments the run_count metric.
- Celery queue depth visible in Prometheus.
```

## Session 5.3 — Grafana dashboards and alerts

```
infra/grafana/ has dashboards/ and datasources/ folders that are likely
empty or sparse. Build the dashboards.

Tasks:
1. Create infra/grafana/datasources/prometheus.yml that auto-provisions
   the Prometheus datasource on startup.
2. Create the following dashboards in infra/grafana/dashboards/ as JSON:
   - platform-overview.json — service health, request rates, error
     rates, p50/p95/p99 latency per service.
   - process-runs.json — runs by tool by status, throughput, duration
     histograms.
   - spc.json — SPC alerts over time, top rules triggered, alert MTTR.
   - celery.json — queue depth, task throughput, failure rate.
   - database.json — connections, slow queries (if pg_stat_statements
     extension enabled), pool saturation.
3. Add Prometheus alerting rules in infra/prometheus/alerts.yml for:
   - Service down for >2min.
   - Error rate >5% for 5min.
   - Celery queue depth >100 for 10min.
   - DB connection pool >80% for 5min.
   - SPC alert rate spike (anomaly).
4. Wire alerts to Alertmanager (add to docker-compose) routed to a
   webhook for now; document Slack/email integration in
   docs/deployment/ALERTING.md.

Acceptance:
- Open Grafana, see five dashboards with live data from a running stack.
- Stop a service; alert fires within 3min.
- Fire 100 errors; alert fires.
```

---

# Phase 6 — Storage & Data Lifecycle

## Session 6.1 — MinIO/S3 integration

```
MinIO runs in compose but no code uses it. Telemetry blobs, run
artifacts, ML model files, and exports should be in object storage,
not the database.

Tasks:
1. Add `boto3` to services/shared/requirements.txt.
2. Create services/shared/storage/object_store.py with:
   - get_client() that reads MINIO_ENDPOINT, AWS_ACCESS_KEY_ID,
     AWS_SECRET_ACCESS_KEY, MINIO_BUCKET env vars.
   - upload_file(local_path, key) → presigned URL.
   - download_file(key, local_path).
   - presigned_url(key, expiry=3600).
3. Refactor:
   - CVD/Diffusion/Oxidation telemetry blobs (currently JSONB?) — move
     bulk samples to S3, keep summary stats and pointer in DB.
   - ML model artifacts (services/analysis/app/ml/vm/model_registry.py)
     — store .pkl/.onnx files in S3, keep metadata in DB.
   - Export jobs — write CSV/Parquet outputs to S3, return presigned
     URLs to clients.
4. Add lifecycle policies:
   - Telemetry blobs older than 90 days → cold tier (or delete).
   - Export files older than 7 days → deleted.
5. Update Alembic to add s3_key columns where needed; backfill existing
   data to S3 in a one-shot script under scripts/.

Acceptance:
- A new run's bulk telemetry lands in S3, not the DB.
- The export endpoint returns a presigned URL.
- A script `scripts/backfill_telemetry_to_s3.py` migrates existing
  large JSONB rows.
- DB size shrinks measurably after backfill on a representative dataset.
```

## Session 6.2 — Data retention and archival

```
With 7 process modules running 24/7, telemetry will dominate DB and S3
costs. Define and implement retention.

Tasks:
1. Read with me first: confirm retention policies. Defaults:
   - Hot DB tables (recipes, runs, results): retain forever.
   - Telemetry summaries in DB: 1 year.
   - Telemetry raw blobs in S3 hot tier: 90 days.
   - Telemetry raw blobs in S3 cold tier (Glacier): 5 years.
   - Audit logs: 7 years.
   - Export files: 7 days.
2. Implement Celery beat jobs that run nightly to enforce the policies.
   Each job: count what would be affected, log it, then delete/archive.
3. Add a "dry run" mode controlled by env var.
4. Add a kill switch: an admin endpoint that pauses retention jobs.
5. Write tests that verify the jobs actually delete the expected rows
   and don't touch others.

Acceptance:
- `RETENTION_DRY_RUN=true` by default in dev.
- A scheduled nightly job logs what it would delete without deleting.
- In a test, flipping dry-run off actually deletes expired test rows.
```

## Session 6.3 — Backup and restore

```
No documented backup procedure exists. Tasks:

1. Add a Postgres backup CronJob to k8s/base/backup/. It runs daily,
   pg_dump → compressed → uploaded to a separate S3 bucket with
   versioning enabled.
2. Add a MinIO replication config (mc mirror) to a separate bucket for
   off-cluster backup.
3. Document restore procedures in docs/operations/BACKUP_RESTORE.md.
4. Schedule a quarterly restore test as a one-shot Routine (use the
   /schedule skill to create it).
5. Add monitoring: a metric `backup_last_success_timestamp_seconds` per
   target; alert if >36h old.

Acceptance:
- Daily backups run in staging; verified by checking S3.
- Restore-to-fresh-DB completes without errors using documented steps.
- Backup-staleness alert fires if backup is paused.
```

---

# Phase 7 — Frontend Hardening

## Session 7.1 — Global state management

```
apps/web/ has 20+ pages and only AuthContext + ad-hoc hooks. State that
needs to be global (current user, selected tool, in-flight runs,
notification queue) is currently prop-drilled or refetched.

Tasks:
1. Pick Zustand (recommended for this size — lighter than Redux, no
   boilerplate, good TS ergonomics).
2. Create apps/web/src/stores/ with:
   - useAuthStore.ts — replaces AuthContext.
   - useToolStore.ts — currently selected tool/recipe.
   - useNotificationsStore.ts — toast queue, persisted to sessionStorage.
   - useRunsStore.ts — in-flight runs, polled or WebSocket-driven.
3. Migrate AuthContext consumers to useAuthStore.
4. Audit all useState calls in pages — anything that lives across
   navigation should move into a store.

Constraints:
- Do NOT replace React Query. It owns server state. Stores own client
  state.
- Keep stores small and focused. No "rootStore".

Acceptance:
- AuthContext is removed.
- Navigating between pages does not refetch user info.
- Notifications survive page navigation.
```

## Session 7.2 — Error boundaries, loading states, retry logic

```
Audit apps/web/src/app/ for:
1. Pages that don't have an error boundary.
2. Pages that show a blank screen during data fetch instead of a
   skeleton or spinner.
3. Fetch calls without retry logic.

Tasks:
1. Add a global ErrorBoundary in apps/web/src/components/ErrorBoundary.tsx
   that catches render errors, logs them to the backend, and shows a
   friendly fallback with a "Reload" button.
2. Wrap each route segment's layout.tsx with the boundary.
3. Use React Query's `useQuery` retry config: 3 retries with exponential
   backoff for GET; no retries for mutations (handle in onError).
4. Replace blank loading states with shadcn/ui Skeleton components
   shaped like the eventual content.
5. Add a global toast on network errors using sonner (already a dep).

Acceptance:
- Throwing in a page component shows the error boundary, not a blank
  white screen.
- Killing the backend mid-page shows toasts and skeletons, not blank
  pages.
- The error log endpoint receives client errors with stack traces.
```

## Session 7.3 — Accessibility audit

```
Run an a11y audit on every page. Tasks:

1. Install @axe-core/react in dev mode.
2. For every page in apps/web/src/app/, run axe and capture violations.
3. Produce docs/frontend/A11Y_AUDIT.md with one section per page and
   one row per violation.
4. Fix the high-severity violations (color contrast, missing labels,
   keyboard navigation traps, missing alt text). Defer low-severity to
   a follow-up.
5. Add `eslint-plugin-jsx-a11y` to the lint config and treat its rules
   as errors.

Acceptance:
- A11Y_AUDIT.md exists.
- Zero high-severity axe violations on key pages: login, dashboard,
  CVD workspace, samples, results.
- ESLint fails the build on jsx-a11y violations.
```

## Session 7.4 — End-to-end tests with Playwright

```
There are zero frontend tests. Tasks:

1. Add Playwright to apps/web/.
2. Write e2e tests for the golden paths:
   - Login → dashboard renders.
   - Create a sample → see it in samples list.
   - Create a CVD recipe → approve it → start a run → see telemetry
     stream → see SPC chart populate.
   - Export run results to CSV → download succeeds.
   - Create user (admin only) → log in as that user → role enforced.
3. Add a Playwright job to .github/workflows/ci.yml that boots the full
   stack via docker-compose, seeds demo data, and runs the e2e suite.
4. Capture screenshots and traces on failure; upload as CI artifacts.

Acceptance:
- `npm run test:e2e` passes locally.
- CI runs e2e on every PR and fails on regression.
- Failure traces are downloadable from the CI run.
```

---

# Phase 8 — Testing, CI/CD, Release Engineering

## Session 8.1 — Unit test coverage to 80%

```
Current state: 23 test files, mostly per-session integration tests.
Realistic unit coverage is likely <70% despite a 70% gate in pytest.ini.

Tasks:
1. Run `pytest --cov=services --cov-report=term-missing` and capture
   the per-module report.
2. Produce docs/testing/COVERAGE_BASELINE.md with current coverage per
   module.
3. Identify the 10 lowest-covered, highest-criticality modules
   (auth, RBAC, recipe approval, run lifecycle, SPC engine,
   physics models, OIDC, retention jobs, multitenancy guards,
   telemetry persistence).
4. Write unit tests to bring those 10 to ≥80%.
5. Bump the coverage gate to 80% globally.
6. Add per-module coverage gates so a regression in auth (e.g. drops
   to 75%) fails the build even if global is still 80%.

Acceptance:
- `make test` passes with the new gate.
- Coverage report shows ≥80% on the 10 critical modules.
- A deliberate regression in auth drops coverage and fails CI.
```

## Session 8.2 — Contract tests between services and frontend

```
Frontend calls 4 backends. There is no contract test ensuring the API
shapes match what the frontend expects. Tasks:

1. Generate OpenAPI specs for every FastAPI service (FastAPI already
   produces them at /openapi.json).
2. Save snapshots of each spec to schemas/openapi-{service}.json. Add a
   CI check that diffs the live spec against the snapshot — any
   breaking change requires an explicit snapshot update.
3. Generate TypeScript types from each OpenAPI spec using
   openapi-typescript. Output to apps/web/src/types/api/.
4. Refactor apps/web/src/lib/api-client.ts to use the generated types.
5. Add a CI job that regenerates types and fails if the diff is dirty
   (i.e. someone changed the API but didn't regenerate types).

Acceptance:
- Adding a field to a backend model and not updating the snapshot fails
  CI.
- Generated TS types are used in api-client.ts.
- Frontend type errors when backend signatures change.
```

## Session 8.3 — Build pipeline: per-service images, registry, signing

```
.github/workflows/ci.yml and cd.yml exist; audit and improve.

Tasks:
1. Read both workflows. List what they currently do.
2. Restructure CI to run jobs in parallel per service (analysis, lims,
   process_control, web). Each job: install, lint, type-check, test.
3. Add a build job that builds each service's Docker image, tags it
   with the git SHA, and pushes to a container registry (GitHub
   Container Registry by default; user can switch).
4. Sign each image with cosign (keyless, OIDC-based).
5. Add SBOM generation with syft; attach to the image.
6. Add Trivy vulnerability scan; fail build on HIGH or CRITICAL CVEs
   (with an allowlist file for known false positives).
7. Update CD workflow to deploy signed images only.

Acceptance:
- A push to main produces 4 signed, scanned images in the registry.
- A deliberately vulnerable Dockerfile (e.g. an old base image) fails
  the build.
- `cosign verify` succeeds on a published image.
```

## Session 8.4 — Release versioning and changelogs

```
Versions in package.json (web 2.0.0) and FastAPI titles (1.0.0) drift.
No tagged releases. Tasks:

1. Adopt semantic-release or release-please. Recommend release-please
   (Google) for monorepo support.
2. Configure it to:
   - Read commit messages (Conventional Commits).
   - Open a Release PR per service when commits land on main.
   - Tag and create GitHub Releases on merge.
   - Update CHANGELOGs in services/{service}/CHANGELOG.md.
3. Update existing CONTRIBUTING.md (or create) with Conventional
   Commits guidance.
4. Add a commitlint pre-commit hook to enforce.

Acceptance:
- A `feat: ...` commit on main opens a Release PR for the affected
  service.
- Merging the Release PR creates a Git tag and a GitHub Release.
- CHANGELOG.md is auto-updated.
```

---

# Phase 9 — Production Deployment

## Session 9.1 — Helm chart per service

```
k8s/base/ exists with raw manifests. For production we need
parameterization, environment overrides, and dependency management.

Tasks:
1. Convert k8s/base/ Kustomize manifests into a Helm chart at
   charts/spectra-lab/ that includes subcharts for each service.
2. Each subchart has values for:
   - replicaCount
   - image.repository, image.tag, image.pullPolicy
   - resources.{requests,limits}.{cpu,memory}
   - autoscaling.{enabled, min, max, targetCPU}
   - env vars (with secret references via External Secrets Operator)
   - probes (liveness, readiness, startup)
   - ingress hostname and TLS
3. Add chart dependencies for:
   - bitnami/postgresql
   - bitnami/redis
   - minio/minio
   - prometheus-community/kube-prometheus-stack
4. Provide three values files: values.dev.yaml, values.staging.yaml,
   values.production.yaml.
5. Lint the chart with `helm lint` and template it dry-run.
6. Migrate the existing k8s/base/ manifests behind the Helm chart;
   delete them after verifying parity.

Acceptance:
- `helm install spectra-lab charts/spectra-lab -f values.staging.yaml
  --dry-run` produces valid YAML for every resource.
- Probes and autoscaling defined for every service.
- External Secrets references defined for all sensitive env vars.
```

## Session 9.2 — Staging environment

```
Tasks:
1. Provision a staging Kubernetes cluster (managed: GKE/EKS/AKS — pick
   with me first; default GKE Autopilot for simplicity).
2. Set up the IdP (Keycloak from Phase 4) in staging.
3. Deploy via Helm with values.staging.yaml.
4. Wire CI/CD to auto-deploy main → staging on every merge.
5. Seed staging with demo data (reuse seed_demo.py).
6. Verify all 5 Grafana dashboards show live data.
7. Run e2e tests against the staging URL on a schedule (every 30 min)
   and alert on failure.

Acceptance:
- staging.spectra-lab.example.com is reachable with TLS.
- All services healthy.
- e2e tests green against staging.
- Auto-deploy works end-to-end.
```

## Session 9.3 — Production deployment with blue/green

```
Tasks:
1. Provision production cluster.
2. Configure DNS: app.spectra-lab.example.com.
3. Deploy via Helm with values.production.yaml.
4. Set up Argo Rollouts (or Flagger) for blue/green deployment.
5. Configure progressive rollout:
   - 10% traffic for 5 min, automated metrics check (error rate,
     p99 latency) before progressing.
   - 50% for 5 min, check.
   - 100%.
   - Auto-rollback on metric breach.
6. Configure cluster autoscaling (cluster autoscaler + HPA per service).
7. Set resource quotas per namespace.
8. Set up cross-region database replication (read replica).

Acceptance:
- A production deploy executes blue/green and reports stage progression.
- A deliberately-broken release auto-rolls back.
- Production HPA scales analysis service under load test.
```

## Session 9.4 — Runbooks, on-call, and go-live

```
Final pre-launch tasks:

1. Write runbooks under docs/operations/runbooks/ for:
   - service-down.md
   - high-error-rate.md
   - high-latency.md
   - db-connection-saturation.md
   - celery-queue-backed-up.md
   - spc-alert-storm.md
   - failed-deploy-rollback.md
   Each runbook: symptoms, diagnostic commands, remediation steps,
   escalation criteria.
2. Set up on-call rotation in PagerDuty (or chosen tool). Wire
   Alertmanager → PagerDuty.
3. Create an incident response template under
   docs/operations/INCIDENT_TEMPLATE.md.
4. Run a game day:
   - Inject failures (kill a pod, partition the DB, fill the disk)
   - Verify alerts fire correctly.
   - Verify runbooks lead to resolution.
   - Time to detect, time to resolve.
5. Capacity planning:
   - Load test to 10x current expected traffic.
   - Document breaking points and mitigations.
6. Go/no-go checklist in docs/operations/GO_LIVE_CHECKLIST.md.
7. Schedule a follow-up Routine for 1 week post-launch to review
   metrics and incidents.

Acceptance:
- All 7 runbooks exist and have been validated by simulating the
  scenario.
- Game day completes with all simulated incidents resolved within SLO.
- Go-live checklist signed off.
```

---

# Cross-Cutting Conventions for Every Session

When executing any session prompt above, the agent should:

1. **Read first, write second.** Always read every file you intend to
   modify before editing. Never assume structure from filenames.

2. **Plan, then execute.** For sessions touching >5 files, produce a
   plan first and stop for confirmation. The Explore agent or Plan
   agent is appropriate.

3. **One concern per commit.** Even within a session, split commits
   logically. A "move + import update" commit is fine; "move + import
   update + add tests + fix unrelated bug" is not.

4. **Tests before merge.** Every session that changes behavior must add
   or update tests. A session that only refactors must show the
   existing test suite still passes.

5. **No new TODOs.** If you can't finish something, surface it to the
   user, don't bury it in a `# TODO` comment. The codebase already has
   too many.

6. **Update docs in the same PR.** README, runbooks, architecture
   diagrams — if behavior changes, docs change with it.

7. **Never bypass auth, CORS, or migrations to "make it work."** If
   something is hard because of a guardrail, that's the guardrail
   doing its job. Fix the underlying issue.

8. **Run the full local stack at the end of each session.** `make
   dev-up && make smoke-test`. If smoke fails, the session is not done.

---

# Estimated Effort

- Phase 1 (hygiene): 1–2 weeks
- Phase 2 (finish services): 3–4 weeks
- Phase 3 (data integrity): 1–2 weeks
- Phase 4 (auth/security): 2–3 weeks
- Phase 5 (observability): 2 weeks
- Phase 6 (storage/lifecycle): 2 weeks
- Phase 7 (frontend): 2–3 weeks
- Phase 8 (CI/CD/testing): 2–3 weeks
- Phase 9 (production deploy): 3–4 weeks

**Total: ~5–6 months of focused work** for a single dedicated engineer
+ Claude Code sessions, or ~3 months with two engineers in parallel.

The first three phases (hygiene, finish-services, data-integrity) are
the highest-leverage. After Phase 3, the platform is genuinely
"complete" — Phases 4–9 are about making it production-ready, not
making it functional.

# SPECTRA-Lab

A semiconductor characterization and manufacturing-execution platform. Combines a Python/FastAPI backend, a Next.js 14 frontend, PostgreSQL persistence, and a Celery+Redis async layer into one repo. Covers metrology (electrical, optical, structural, chemical), process control (CVD, PVD, CMP, Diffusion, Oxidation, Ion Implant, RTP), SPC, ML/virtual-metrology, and a LIMS/ELN.

> **Project status (2026-06-09):** the multi-phase remediation pass is **complete** — the platform is functionally whole and honest end-to-end: real DB-backed login authorizes all three services, every one of the ~68 sidebar routes fetches real backend data, every characterization method is backed by real physics, and there are **zero silently-fabricated values** anywhere in the UI. See [`docs/REMEDIATION_STATUS.md`](docs/REMEDIATION_STATUS.md) for the authoritative current state and the [Remediation pass](#remediation-pass-2026-05--2026-06) section below.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  apps/web                Next.js 14 frontend (port 3012)        │
└────────────────────────────┬────────────────────────────────────┘
                             │  REST + WebSocket
┌────────────────────────────┴────────────────────────────────────┐
│  services/                                                       │
│    analysis           FastAPI: CVD, Diffusion, Oxidation, PVD,  │
│                       CMP, SPC, Calibration, ML  (port 8001)    │
│    lims               FastAPI: samples, recipes, SOPs, ELN      │
│                       (port 8002)                                │
│    process_control    FastAPI: Ion Implant, RTP, Jobs,          │
│                       WebSocket telemetry  (port 8003)          │
│    shared             SQLAlchemy models, JWT/RBAC, SPC engine   │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────┴────────────────────────────────────┐
│  PostgreSQL 15 (5435)   Redis 7 (6381)   MinIO   Prometheus     │
│  Alembic migrations     Celery worker + beat + Flower (5555)    │
└─────────────────────────────────────────────────────────────────┘
```

Detailed reference: [`docs/architecture/`](docs/architecture/), [`docs/REPOSITORY_STRUCTURE.md`](docs/REPOSITORY_STRUCTURE.md).

## Quick start

### Prerequisites

- Docker and Docker Compose
- (Optional, for non-Docker dev) Python 3.11+, Node.js 20+

### Bring up the stack

```bash
git clone https://github.com/alovladi007/SPECTRA-Lab.git
cd SPECTRA-Lab

export DATABASE_URL="postgresql+psycopg://spectra:spectra@localhost:5435/spectra"
make smoke-test-build
```

`make smoke-test-build` builds all images, starts `db`, `redis`, `analysis`, `lims`, and `web`, and probes each `/health` endpoint. On success it prints the URLs below.

### Service URLs

| Service | URL |
|---|---|
| Web (Next.js) | http://localhost:3012 |
| Analysis API + Swagger | http://localhost:8001/docs |
| LIMS API + Swagger | http://localhost:8002/docs |
| Process Control API + Swagger | http://localhost:8003/docs |
| PostgreSQL | localhost:5435 (`spectra` / `spectra`) |
| Redis | localhost:6381 |
| Flower (Celery monitor) | http://localhost:5555 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3001 (`admin` / `admin`) |

### Common commands

```bash
make help            # list every Makefile target
make dev-up          # docker compose up -d (everything)
make dev-down        # docker compose down (volumes preserved)
make dev-logs        # tail logs
make migrate         # apply Alembic migrations
make seed-db         # populate demo data
make test-collect    # show what pytest collects (debugging)
```

For the canonical local-dev environment (ports, env vars, known issues), see [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

### Native dev (Docker fallback)

If Docker is broken or you want faster inner-loop iteration, the repo ships a complete native (Homebrew-based) dev path: `brew bundle install && make dev-native-up && make venv-analysis && make serve-analysis`. Native uses Postgres on 5432 and Redis on 6379 so it doesn't collide with the Docker stack. Full story: [`docs/dev-native.md`](docs/dev-native.md).

## Repository layout

```
apps/web/                   Next.js 14 + React 18 + Tailwind + shadcn/ui
  src/app/                  Routes: cvd, dashboard, data, experiments,
                            login, process-control, results, samples,
                            system

services/
  analysis/app/             CVD, Diffusion, Oxidation, SPC, calibration,
                            predictive maintenance, ML (AutoML, A/B,
                            explainability, monitoring); plus modules/
                            for PVD and CMP. (port 8001)
  lims/app/                 samples, recipes, SOPs, ELN  (port 8002)
  process_control/app/      Ion Implant, RTP, Jobs, WebSocket telemetry,
                            SPC, Virtual Metrology  (port 8003)
  shared/                   SQLAlchemy models, JWT/RBAC, SPC engine,
                            test fixtures

alembic/versions/           15 migration files; chain head =
                            20260604_1800_0015 (PVD/CMP tables)

infra/                      Prometheus + Grafana provisioning
k8s/                        Kustomize base + production overlay
                            (Helm chart land in Phase 9)

docs/                       Architecture, API specs, build plan, archived
                            session reports
scripts/                    Operational scripts (deploy, generators)
tests/                      Cross-service integration tests
```

## Documentation

| Doc | What it covers |
|---|---|
| [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md) | 37-session phased plan from current state to production. Authoritative. |
| [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) | Local-dev URLs, ports, `DATABASE_URL` semantics, smoke-test gaps |
| [`docs/architecture/`](docs/architecture/) | Architecture decisions and design notes |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | High-level roadmap |
| [`docs/DATA_MODEL_SPECIFICATION.md`](docs/DATA_MODEL_SPECIFICATION.md) | Database schema reference |
| [`docs/api/`](docs/api/) | OpenAPI specs and per-service API references |
| [`docs/sessions/`](docs/sessions/) | Per-session implementation notes |
| [`docs/archive/sessions/`](docs/archive/sessions/) | Historical status reports (not authoritative) |

## Capability summary

The platform's domain coverage. Depth varies by area; details and current implementation state live in the docs above.

**Metrology**

- Electrical: 4PP, Hall, I-V, C-V, BJT, MOSFET, Solar Cell, DLTS, EBIC, PCD
- Optical: UV-Vis-NIR, FTIR, Ellipsometry, Photoluminescence, Raman
- Structural: XRD, SEM, TEM, AFM, optical microscopy
- Chemical: XPS, XRF (surface); SIMS, RBS, NAA, etch (bulk)

**Process control & MES** (each has both an engineering "Process Control" UI and a production "MES" dashboard)

- CVD (LPCVD, PECVD, MOCVD, AACVD)
- PVD (sputter, evaporation, PLD)
- CMP
- Diffusion (B, P, As, Sb)
- Oxidation
- Ion Implantation
- RTP

**Cross-cutting**

- SPC: X-bar/R, I-MR, EWMA, CUSUM, Western Electric rules, Cp/Cpk/Pp/Ppk, drift detection
- ML/Virtual Metrology: AutoML (Optuna), forecasting (Prophet), explainability (SHAP/LIME), drift, A/B testing, model registry, online learning
- LIMS/ELN: samples, recipes (with PI approval workflow), SOPs, ELN with e-signatures, exports
- Auth: JWT (HS256/RS256), 4-tier RBAC, multi-tenancy via `organization_id`
- Real-time: WebSocket telemetry; Celery + Redis for background jobs
- Observability: Prometheus + Grafana scaffolding (full wiring in Phase 5)

## Phase progress

The build plan is the authoritative status. Summary as of 2026-05-12:

| Phase | Sessions | Status |
|---|---|---|
| 1 — Hygiene & consolidation | 6 | ✅ done |
| 2 — Finish half-built services | 8 | ✅ done |
| 3 — Data integrity & migrations | 3 | ✅ done |
| 4 — Auth, security, multi-tenancy | 4 | ✅ done |
| 5 — Observability | 3 | ✅ done |
| 6 — Storage & data lifecycle | 3 | ✅ done |
| 7 — Frontend hardening | 4 | 🚧 3/4 (7.1, 7.2, 7.3 done) |
| 8 — Testing, CI/CD, releases | 4 | ⏳ |
| 9 — Production deployment | 4 | ⏳ |

### Phase A — Foundation re-audit (2026-05-11 → present)

The "Phase 1–6 done" claim above was structural-only. A re-audit found
several load-bearing items left as stubs: audit-log table with zero
writers, multi-tenancy filters opt-in only, ~77 SQLAlchemy models
absent from alembic, and 35 F821 real bugs (renamed classes still
referenced in routers). Phase A is the foundation-fix that hardens
those before adding new product surface.

| Step | What | Status |
|---|---|---|
| A1 | Stabilize CI (Black + Ruff baseline, migration 0006, test imports, coverage floor) | ✅ done (PRs #1–#3) |
| A2 | PdM orphan tables → alembic (`equipment_*`, `maintenance_events`) | ✅ done (PR #4) |
| A3 | Audit log writers via SQLAlchemy event listener + `AuditContext` contextvar | ✅ done (PR #5) |
| A4 | Postgres RLS for multi-tenancy (17/27 tables) + GUC plumbing | ✅ done (PR #6) |
| A.next.1 | Backfill `organization_id` on 10 drifted tables → RLS coverage 27/27 | ✅ done (PR #7) |
| A.next.2 | Fix 35 F821 real bugs + re-enable the Ruff rule | ✅ done (PR #8) |
| A6 | OpenTelemetry tracing across all 3 services + Celery | 🔄 in flight (PR #9) |
| A5 | This document refresh | 🔄 in flight |
| A7 | Wire dormant frontend WebSocket hook + `WaferMap.tsx` to real pages | ⏳ |

Phase A is the gate to A7 (frontend) and the deferred sub-items of
Phase 7.4 (Playwright e2e tests) and Phase 8 (CI/CD release engineering).
After Phase A the codebase is honest with itself about its state —
schema matches model, audit trail captures every mutation, Postgres
enforces tenant isolation, every cross-service request emits a trace.

### Remediation pass (2026-05 → 2026-06)

A full four-dimension audit (backend / frontend / auth-db-infra / tests-ci)
found the platform booted but behaved like a convincing shell: auth couldn't
complete end-to-end, ~47/87 frontend pages rendered fabricated data, a tier
of "looks-real" endpoints returned hardcoded numbers, and CI exercised only a
sliver. The phased fix is in [`docs/REMEDIATION_PLAN.md`](docs/REMEDIATION_PLAN.md);
the authoritative end-state is [`docs/REMEDIATION_STATUS.md`](docs/REMEDIATION_STATUS.md).
**The pass is complete** — every phase landed as its own CI-green PR, one
branch (`main`) on origin throughout:

| Phase | What | Status |
|---|---|---|
| 0 | Foundation cleanup: delete dead/damaged code, pin black+ruff (end lint vintage-skew) | ✅ done (#46) |
| 1 | **Auth keystone** — real DB-backed login; one login authorizes all three services | ✅ done (#47, #48, #49) |
| 1a | **Schema/model reconciliation** — migration 0014; fresh `upgrade head` now == the ORM models (was missing 73 cols / carrying 78 orphaned across 22 tables) | ✅ done (#47) |
| 2 | **Backend truth** — de-fake every "looks-real" endpoint: RTP/ion 500s, real Deal-Grove oxidation + least-squares calibration, VM predict → real physics engines, CVD tool-status/recipe, a real predictive-maintenance failure estimator, ML monitoring/explainability (removed forced-drift + seeded-random masquerading as live data), oxidation folded into the unified SPC roll-ups; fixed the audit-context bug that 500'd every authenticated write | ✅ done (#50–#54, #57, #58, #59) |
| 2.x | **Enum name-vs-value sweep** — audited every enum-typed column vs the live DB labels; fixed the `values_callable` bug (DB stores `'horizontal'`, ORM sent `'HORIZONTAL'`) that 500'd create endpoints across oxidation, diffusion, cvd and calibration | ✅ done (#59, #60) |
| 3 | **Frontend wiring + proxy fixes** — replaced the ~47 mock pages with real API calls; fixed the Next-14 path-remap + collection-root trailing-slash proxy bugs; PVD/CMP/ion/RTP/chemical wired | ✅ done (#70–#90) |
| 4 | **Missing characterization methods** — real physics backends + unit tests for 4PP, Hall, solar cell, PCD, DLTS, EBIC (electrical); UV-Vis Tauc, FTIR/Raman, PL, ellipsometry (optical); XRD Bragg/Scherrer, ISO-4287 roughness (structural) | ✅ done |
| 5 | **Test/CI/infra hardening** — all-service CI, frontend typecheck ratchet (now 512, only tightens), celery pinned, SQLite-compatible test models, numpy-2.0 sweep | ✅ done |
| 6 | **Honest-demo surfaces → real features** — the 9 remaining banner surfaces each got a real backend: LIMS users/signatures/custody/reports, FAIR export, data export, batch orchestrator, dashboard SPC, ML training | ✅ done (#95–#103) |
| 7 | **Frontend accuracy pass** — real per-service health indicator (replacing hardcoded "All Systems Operational"/"16/16 Sessions"), honest PVD/CMP MES KPIs, disclosed the two orphan UI-demo pages | ✅ done (#104) |

Demo login after `make seed-db`: `admin@demo.lab` / `admin123` (also pi/engineer/tech/viewer `@demo.lab`).

Migration drift fixed in Session 3.1 + Phase A2/A.next + the remediation
0014 (below): `alembic upgrade head` against a fresh DB now runs cleanly
through 0001→0014, round-trips, AND the resulting schema matches the ORM
models exactly (verified — zero residual drift). `make smoke-test` is the
full-stack regression target.

CD workflow is still disabled (`workflow_dispatch` only) until Phase 8.3
rebuilds it correctly. CI's Lint, Migration Test, Unit Tests
(3.10/3.11/3.12), Integration Tests, Docker Build, Security, and the
**Frontend Typecheck** ratchet (added in Phase 5; fails if the `tsc`
error count regresses past the committed baseline) are all green on
`main` — 14 required checks per PR.

## Contributing

This is a private project; there is currently no `CONTRIBUTING.md`. If you have access and want to land work, the cross-cutting conventions in [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md) apply: read first, plan-then-execute on >5-file changes, one concern per commit, tests with every behavior change, no new TODOs, docs updated in the same PR.

## License

All rights reserved. (No `LICENSE` file is published; treat the contents as proprietary.)

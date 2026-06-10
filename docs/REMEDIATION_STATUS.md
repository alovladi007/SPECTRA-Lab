# SPECTRA-Lab — Remediation Status

_Last updated: 2026-06-10_

This document records the state of the platform after the multi-phase
remediation pass that closed the gaps found in the full 4-dimension audit
(see [`REMEDIATION_PLAN.md`](./REMEDIATION_PLAN.md) for the original plan).

## TL;DR

The platform is **functionally whole and honest end-to-end**:

- Login → authenticated cross-service calls return 200 across all three backends.
- Every backend endpoint that *looks* real returns **genuine compute** or an
  explicit `400`/`503`/empty-but-honest response — no silently fabricated data.
- **Every** characterization method in the nav is backed by real physics.
- The frontend has **zero silent fakes _and_ zero demo banners**: every one of
  the ~68 sidebar routes now fetches real backend data. The 9 former honest-demo
  surfaces (LIMS custody/signatures/reports, fair-export, data/export,
  simulation/batch, dashboard/spc, ml/training, system/users) were each replaced
  with a real endpoint (#95–#103).
- CI now guards the backend (lint, unit/integration tests, migrations) **and**
  the frontend type surface (a ratchet that only tightens).

**60+ PRs merged** across the pass and the post-remediation hardening that
followed (#43–#108). One branch (`main`) on origin throughout; every change
verified live and CI-green before merge.

---

## Phase status

| Phase | Scope | Status |
|---|---|---|
| **0** | Foundation cleanup (docs, dead files, repo hygiene) | ✅ complete |
| **1** | Auth keystone — login → authenticated call returns 200 | ✅ complete |
| **1a** | Schema/model reconciliation (migration 0014; zero residual drift) | ✅ complete |
| **2** | Backend truth — replace fabricated endpoints with real compute | ✅ complete |
| **3** | Frontend wiring + proxy fixes — kill mock pages / fix the proxy | ✅ complete |
| **4** | Missing characterization methods — real method backends | ✅ complete |
| **5** | Test / CI / infra hardening | ✅ complete |
| **H** | Post-remediation hardening (accuracy, resilience, coverage) | ✅ complete |

---

## Phase 1 — Auth keystone

- bcrypt direct (passlib's self-test 500s on modern bcrypt); slowapi login limit
  with a `Response` param for rate-limit headers.
- Postgres RLS multi-tenancy via the `spectra.current_org_id` GUC (fail-closed:
  no GUC → zero rows); admin tenancy bypass for cross-org reads.
- Audit-log `after_flush` listener reads org from `db.info["audit_context"]`
  (FastAPI runs deps + endpoints on separate threadpool calls, so the contextvar
  set in `get_current_user` is stashed on the shared session instead).
- Cross-service: a single `:8002` token authorizes `:8001`/`:8003`.

## Phase 1a — Schema/model reconciliation

- Found 3 instances of the SQLAlchemy **enum name-vs-value** bug (DB enums store
  lowercase values; `SQLEnum(X)` defaults to the member NAME) → every insert
  500'd. Fixed with `values_callable=lambda obj: [e.value for e in obj]`.
- Reconciled 73 missing / 78 orphaned columns across 22 shared tables in
  migration 0014; unified on the canonical `services.shared.db.base.Base`.

## Phase 2 — Backend truth

De-faked the endpoints that returned constants or fed real algorithms fabricated
inputs:

- **VM predict** wired to the real ion/rtp VM engines.
- **Oxidation** uses the real Deal-Grove model; **calibration** computes real
  rmse/r² from an actual fit (not hardcoded 2.5 / 0.98).
- **CVD** tool-status reads the real run table; the websocket streams the run's
  real recipe.
- **Predictive maintenance** computes `predicted_failure_date` /
  `failure_probability` (health + exponential-survival, trend-extrapolated RUL).
- **ML monitoring** (anomaly / drift / forecast) runs the real IsolationForest /
  PSI-KS / polyfit on **provided** data; the synthetic fallback is clearly
  labelled and no longer injects a forced `+= randn*5` drift. `/available-models`
  reads the real VM registry.
- **`GET`/`POST /runs`** schema drift fixed (`operator_id`/`parameters`/
  `error_message` → the real `created_by`; was a `ResponseValidationError` 500).
- **`/results`** got a real list/detail endpoint over the shared `Result` model.

## Phase 3 — Frontend wiring + proxy

- LIMS **samples / sops / eln** wired to the live service (real create + a real
  21 CFR Part 11 ELN e-signature).
- **ML pages** (ab-testing/automl/explainability/monitoring) routed through the
  proxy (were absolute `http://localhost:8001` → CORS-fragile).
- **`/experiments`** → real `/runs`; **`/samples`** (core) → LIMS; honest banners
  where no backend exists.
- **Chemical** (bulk/surface) — fixed a `scipy.trapz` import crash + mounted the
  never-mounted standalone FastAPI sub-apps + added the proxy rewrites.
- **ion-implant / rtp** components → proxy-relative (were absolute `:8003`).
- **SPC split** disambiguated: the analysis process-capability SPC (`:8001`) is
  served under `/api/v1/analysis-spc/*`; the process-control SPC + alerts stays
  on `/api/v1/spc/*` (`:8003`); the client is now authenticated.
- **Proxy trailing-slash chain fix**: FastAPI's `@router.get("/")` 307s to an
  absolute cross-origin `Location` the browser can't follow, and Next 308s the
  other way — both broke the LIMS/runs proxy. Fixed with slashless client paths +
  explicit per-collection rewrites.

## Phase 4 — Characterization methods (all real)

Each method has a pure-function physics backend, a unit test that recovers known
values, a real endpoint, and a wired page.

| Section | Method | Real physics |
|---|---|---|
| Optical | UV-Vis-NIR | Beer-Lambert absorbance, peak DSP, Tauc band gap |
| Optical | FTIR, Raman | rolling-min baseline + scipy peak detection |
| Optical | Photoluminescence | emission peak detection + per-peak energy E=hc/λ (dominant ≈ band gap) |
| Optical | Ellipsometry | exact two-phase pseudo-dielectric inversion → ⟨ε⟩, pseudo n,k |
| Structural | XRD | scipy peaks → Bragg d-spacing → Scherrer crystallite size |
| Structural | Microscopy | ISO-4287 roughness (Ra/Rq/Rz/Rt, skew/kurtosis) from a profile |
| Electrical | BJT, MOSFET, C-V | Gummel β, Vth/gm/SS, MOS/Schottky doping |
| Electrical | BJT/MOSFET advanced | same real endpoints (no longer mock) |
| Electrical | Hall, four-point probe | carrier type/conc/mobility; sheet resistance |
| Electrical | Solar cell | Voc/Isc, fill factor, efficiency from an I-V sweep |
| Electrical | PCD | minority-carrier lifetime (log-linear decay fit) |
| Electrical | DLTS | trap activation energy + cross-section (Arrhenius) |
| Electrical | EBIC | minority-carrier diffusion length (line-scan decay) |

**Every characterization method in the nav is real** — the optical family
(UV-Vis/FTIR/Raman/PL/ellipsometry), structural (XRD/microscopy), and the entire
electrical set.

> The repo's older `methods/electrical/{hall_effect,four_point_probe,
> solar_cell_analysis,dlts_analysis,iv_characterization}.py` were **corrupted**
> (pasted from rendered markdown: `__name__`→`**name**`, smart quotes, lost
> indentation — they didn't import). The Phase-4 methods were written clean from
> scratch rather than reconstructed; the corrupted files were **deleted** (#93).

## Phase 5 — Test / CI / infra hardening

- **Frontend typecheck ratchet** — CI had zero frontend coverage; now `tsc
  --noEmit` runs on every PR and fails on any new error vs the committed baseline
  (`apps/web/tsc-baseline.txt`, currently **512**, down from 692 as mock pages
  were replaced). Wired into the required `status` gate.
- **`celery`** declared in root `requirements.txt` (the CI unit env installed only
  root reqs, so task-module imports failed).
- **SQLite-compatible test models** — `@compiles` shims (JSONB→JSON,
  UUID→CHAR(36), ARRAY→JSON) on the SQLite test dialect so tests can
  `create_all` the real CVD/PdM models; fixed a duplicate-index bug.
- **`np.trapz`** numpy-2.0 landmine swept across the repo.
- **PVD/CMP** tables provisioned via migration 0015; proxy prefix corrected; the
  4 pages wired to real data. Restored the missing `alembic/script.py.mako`.

---

## Phase H — Post-remediation hardening

After the remediation closed, a re-audit + verification sweep drove a hardening
pass — each its own CI-green PR:

- **Honest-demo surfaces → real features** (#95–#103): LIMS users/signatures
  (#95), the SPC/AutoML/FAIR/data-export wirings, **chain-of-custody** (#101,
  real `CustodyEvent` backend + page), the **on-demand report engine** (#102,
  PDF/CSV over real org data), and the **Batch Job Manager** wired to the real
  `/api/jobs` orchestrator (#103). This took the nav to **zero demo banners**.
- **Frontend accuracy pass** (#104): replaced hardcoded "All Systems
  Operational" / "16/16 Sessions" claims (sidebar **and** dashboard) with a
  **real health poll** of the three backends (`useSystemHealth` → `/healthz/*`);
  made the PVD/CMP MES KPI cards honest (real counts or `—`, not fabricated `0`)
  with health-backed status + corrected endpoint labels; and disclosed the two
  non-nav orphan UI-demo pages (`ml/forecast`, `ml/anomaly`) with honest banners.
- **Broker resilience** (#106): the standalone ion/RTP submit + cancel endpoints
  (and the jobs orchestrator) now wrap `apply_async`/`revoke` in a shared
  `best_effort` helper, so a Celery broker outage can't 500 an already-committed
  run. Also fixed a real `validate_rtp_recipe` `abs(None)` crash on hold segments.
- **Test coverage for the new endpoints** (#107, #108): integration suites for
  every LIMS endpoint added during the arc — chain-of-custody (11 tests) and
  users + signatures (7 tests) — covering list/create/filter, auth, and org
  isolation. Full LIMS suite: **39 passing**.

---

## Final frontend state (every sidebar route)

- **Wired to real backends** — Data/LIMS/STDF, all ML pages, manufacturing MES,
  simulation, **every** Electrical + Optical (UV-Vis/FTIR/Raman/PL/ellipsometry) +
  Structural (XRD/microscopy) method, equipment, instruments, vm-models, PVD/CMP.
- **Zero silent fakes** — verified by an automated sweep (no page renders
  `Math.random`/`generateMock` data without either a real API call or a banner).
  The two remaining `Math.random` pages (`ml/forecast`, `ml/anomaly`) are
  **non-nav orphan routes** that showcase UI components; they now carry an honest
  `DemoBanner` pointing to their real wired equivalent (ML → Monitoring Dashboard).
- **Live system-health indicator** — the sidebar footer and the dashboard
  "Platform Status" tile poll the three backends' `/health` (proxied under
  `/healthz/*`) and show real status, replacing the former hardcoded
  "All Systems Operational" / "16/16 Sessions ✓" strings.
- **MES dashboards show real data, not placeholders** — the PVD/CMP MES KPI
  cards derive from `/api/pvd/runs` (or honest `—` where no metric source
  exists) and their "System Status" panels reflect real `/api/{pvd,cmp}/health`
  (the previously hardcoded "Connected/Ready/Online" badges + wrong
  `/api/v1/...` endpoint labels are gone).
- **Every nav-reachable honest-demo surface is now a real backend** — all 9 of
  the former banner pages (`grep -rln DemoBanner` over the **nav-reachable**
  routes → none; only the two orphan demos above retain a disclosure banner):

  | Former banner page | How it was made real |
  |---|---|
  | LIMS custody | `services/lims/app/api/custody.py` over the existing `CustodyEvent` model (#101) |
  | LIMS signatures | `services/lims/app/api/signatures.py` e-signature ledger (#95) |
  | LIMS reports | `services/lims/app/api/reports.py` — on-demand PDF/CSV report engine (#102) |
  | fair-export | `services/analysis/app/api/v1/fair_routes.py` FAIR export endpoint (#99) |
  | data/export | client-side export of real fetched data (#100) |
  | simulation/batch | wired to the real process_control `/api/jobs` orchestrator (#103) |
  | dashboard/spc | wired to the analysis-spc service (#98) |
  | ml/training | wired to the AutoML training endpoints (#97) |
  | system/users | `services/lims/app/api/users.py` org user directory (#95) |

---

## Known limitations / remaining work

- **CMP** has no list-all-runs endpoint (only by-id / by-layer), so its pages
  show an operational-status panel rather than a runs table.
- **Ellipsometry** is the exact two-phase (bulk) pseudo-dielectric inversion;
  a full n/k/thickness multilayer-model regression is a heavier future
  enhancement (the pseudo-⟨ε⟩ readout is correct and standard as-is).
- All 9 former banner surfaces are now backed by real endpoints (see table
  above); none remain honest-demo.
- **Frontend pre-existing type errors (512)** are held flat by the ratchet and
  driven down as mock pages are replaced (692 → 512), but not yet at zero.
- **CI test matrix** — the **analysis** and **LIMS** trees both gate now: CI's
  Unit job runs `services/analysis/tests/unit` (with coverage) **and**
  `services/lims/tests` (`--no-cov`, shared in-memory SQLite — no Postgres
  needed), so the samples/recipes/sops/eln, reports, custody, and
  users+signatures suites are enforced. The **process_control**
  broker-resilience tests (`test_jobs_cancel_resilience.py`,
  `test_ion_rtp_submit_resilience.py`) also gate now as a curated `--no-cov`
  subset — they mount routers over the in-memory JobStore and touch no DB. The
  **full** pc tree is still local-only; bringing it into CI needs the pc-local
  SQLAlchemy models (raw `UUID` columns) made SQLite-compatible first.
- The integration job's test step is `continue-on-error: true` (advisory, not
  gating) — a known soft spot to tighten when the integration suite is stable.

---

## How to run & verify

```bash
# Postgres + Redis (Docker): spectra-db on :5435, spectra-redis on :6381
docker start spectra-db spectra-redis

# Backends (env from .env): analysis :8001, lims :8002, process_control :8003
#   analysis:        cd services/analysis && PYTHONPATH=<repo> uvicorn app.main:app --port 8001
#   lims:            uvicorn services.lims.app.main:app --port 8002
#   process_control: cd services/process_control && PYTHONPATH=<repo>:. uvicorn app.main:app --port 8003

# Frontend (Next dev proxy): :3011
cd apps/web && npm run dev -- -p 3011

# Demo login: admin@demo.lab / admin123
```

Health: `GET :8001/health`, `:8002/health`, `:8003/health` → 200.
Cross-service auth: a `:8002` login token returns 200 on `:8001`/`:8003`.
Frontend type gate: `cd apps/web && npm run typecheck:ratchet`.

# SPECTRA-Lab — Full-Functionality Remediation Plan

> Status: planning doc. Produced from a four-dimension ground-truth audit (backend / frontend / auth-db-infra / tests-ci) run 2026-05.
> Every gap below is anchored to a real `file:line`. Nothing here is speculative.

## TL;DR — the platform's actual state

The platform **does not fail by crashing** — all three services import and boot cleanly. It fails by being a **convincing shell**:

1. **Auth cannot complete end-to-end.** Login "succeeds" but every authenticated API call 401s, for two independent reasons: the frontend never attaches the bearer token on the failing routes, and the logged-in identity has no matching row in the DB.
2. **~47 of 87 frontend pages render fabricated data** (hardcoded arrays / `Math.random` / mock "session" components with zero network calls).
3. **A tier of backend endpoints return fake numbers** that look real (VM predict returns `{}`, oxidation/calibration simulation fabricated, CVD tool-status hardcoded, predictive-maintenance has no predictor, ML monitoring uses seeded `np.random`).
4. **CI exercises a sliver** — only `analysis/tests/unit` runs; the largest test body (process_control) doesn't even collect from the repo root; the frontend has zero tests and zero CI.
5. **Dead/damaged code** — 9 non-compiling Python files, 1 compile-broken `.tsx` (`AppShell.tsx`, 227 errors), 4 unintegrated multi-thousand-line "session dump" files.

The good news: the **database schema is healthy** (13 linear migrations, no drift, real RLS plumbing for reads), the **STDF / equipment / instruments / CVD / diffusion / oxidation** backends are genuinely real, and the **auth primitives exist** — they're just not connected. This is a *wiring + truth* problem, not a *rebuild* problem.

---

## Severity model

- **P0 — keystone**: blocks all authenticated functionality. Nothing else can be verified until these land.
- **P1 — fake-but-looks-real**: endpoints/pages that return fabricated data under a real-looking contract. These are the dangerous ones — they pass a glance.
- **P2 — missing surface**: capability advertised in nav/docs but not implemented.
- **P3 — trust/health**: tests, CI, dead code, reproducibility.

---

## Phase sequencing & dependency graph

```
Phase 0 (cleanup)  ──┐
                     ├─> Phase 1 (AUTH keystone) ──> Phase 3 (frontend wiring) ──┐
Phase 2 (backend     │                                                            ├─> Phase 5 (test/CI/infra harden)
   truth) ───────────┘──────────────────────────> Phase 4 (missing methods) ─────┘
```

- **Phase 0** is independent — do it first, it de-risks everything.
- **Phase 1 is the keystone.** Until login→authenticated-call returns 200, you cannot manually verify any other fix.
- **Phase 2** (backend truth) can proceed in parallel with Phase 1 but is *verified* after Phase 1.
- **Phase 3** (frontend wiring) depends on both 1 (auth) and 2 (real endpoints to call).
- **Phase 4** (missing electrical/analytics methods) is independent backend work; its UI wiring rides Phase 3's patterns.
- **Phase 5** hardens everything once it exists.

Each phase below has a **ready-to-paste prompt**. Run them in order; within a phase the prompt is self-contained.

---

# Phase 0 — Foundation cleanup (P3, ~0.5 day)

**Goal:** clean compile across the whole repo, no dead/shadowing modules, dependency mismatch fixed, lint pinned. Makes every later phase's diffs legible.

**Gaps closed:**
- 9 non-compiling Python files (8 markdown-damaged electrical legacy + `packages/common/semiconductorlab_common/units.py`).
- 1 compile-broken `.tsx`: `apps/web/src/components/layout/AppShell.tsx` (227 TS errors, smart quotes).
- Duplicate legacy-vs-new electrical modules (`bjt_analysis.py` shadows `bjt.py`, etc.).
- 4 unintegrated "session dump" files (`session6_advanced_modules.py`, `session7_*_analyzer.py`, `session15_lims_eln_complete_implementation.py`).
- Dep mismatch: `requirements.txt` ships `python-jose` but `services/shared/tests/test_auth.py` imports `jwt` (PyJWT). Either add `PyJWT` or port the test to `jose`.
- Lint vintage-skew: CI installs unpinned `black ruff` (`.github/workflows/ci.yml:40`); pre-commit runs neither. Pin both in CI and add them to `.pre-commit-config.yaml`.

### Phase 0 prompt

```
Do a foundation cleanup pass on /Users/vladimirantoine/Projects/SPECTRA-Lab. One-branch policy: branch from main, one PR, wait for green before the next phase.

1. Decide the fate of the 8 markdown-paste-damaged electrical files in
   services/analysis/app/methods/electrical/{bjt_analysis,mosfet_analysis,cv_profiling,
   four_point_probe,solar_cell_analysis,dlts_analysis,hall_effect,iv_characterization}.py.
   They won't compile, are imported by NOTHING, and are excluded in pyproject.toml's
   black/ruff config. For the three that already have clean rewrites
   (bjt.py / mosfet.py / cv_profiling_lite.py), DELETE the damaged legacy twin and remove
   it from the pyproject exclude lists. For the five with no clean twin
   (four_point_probe, solar_cell_analysis, dlts_analysis, hall_effect, iv_characterization),
   leave the files for now but ADD a one-line module docstring `# DAMAGED — pending Phase 4 rewrite`
   so they're tracked, and keep them excluded. (Phase 4 rewrites them.)
2. Fix or quarantine packages/common/semiconductorlab_common/units.py (SyntaxError U+201C at
   line 3). It's imported nowhere. Either repair the smart quotes if the content is salvageable,
   or add it to the lint excludes AND open a tracking note. Verify `python -m py_compile` passes
   on every .py outside the documented exclude set.
3. Repair apps/web/src/components/layout/AppShell.tsx — it's markdown-paste-damaged (smart quotes
   in imports/strings, 227 tsc errors). Confirm whether ANYTHING imports it (grep). If it's
   genuinely unused legacy (AppSidebar.tsx is the live nav), DELETE it. If something imports it,
   repair the smart quotes so `npx tsc --noEmit` no longer reports errors in that file.
4. Move the 4 unintegrated session-dump files (services/analysis/app/methods/electrical/session6_advanced_modules.py,
   services/analysis/app/methods/optical/session7_ftir_analyzer.py,
   services/analysis/app/methods/optical/session7_uvvisnir_analyzer.py,
   services/lims/app/lims/session15_lims_eln_complete_implementation.py) into a clearly-marked
   docs/legacy-reference/ folder (do NOT delete — they may hold real algorithm intent for Phase 4),
   and confirm nothing imports them.
5. Fix the jwt/jose dependency mismatch: services/shared/tests/test_auth.py imports `jwt`.
   Add `PyJWT` to requirements.txt OR rewrite the test against the `jose` lib already shipped.
   Make `python -m pytest services/shared/tests/test_auth.py` collect and pass.
6. Pin lint: in .github/workflows/ci.yml pin black and ruff to the exact local versions
   (black 26.3.1, ruff 0.15.12) and add the same black+ruff as hooks in .pre-commit-config.yaml
   so local == CI. Run `black --check` and `ruff check` locally to confirm clean.

Acceptance: `python -m py_compile` clean across non-excluded tree; `npx tsc --noEmit` shows no
AppShell errors; test_auth collects; black/ruff pinned and green. Open the PR, report CI status.
```

---

# Phase 1 — Auth keystone (P0, ~1.5 days) ⭐ HIGHEST PRIORITY

**Goal:** a user logs in once and every authenticated API call across all three services returns 200. This is the single most important phase — it unblocks manual verification of everything else.

**Root-cause chain (both must be fixed):**
- **Break #1 — frontend never sends the token.** `apps/web/src/lib/api-client.ts:19-47` `fetchAPI` sets only `Content-Type`, never reads `auth_tokens`, never sets `Authorization`. STDF pages call bare `fetch('/api/v1/stdf/imports')` with no headers (`dashboard/page.tsx`, `stdf/page.tsx:198`, `stdf/history/page.tsx:107`, `stdf/history/[id]/page.tsx:189`). A *correct* auth-injecting client exists but is unused: `apps/web/src/lib/api.ts:11-21` (`getAuthHeader()`).
- **Break #2 — login identity ≠ DB identity.** `services/lims/app/api/auth.py:83-119` `DEMO_USERS` has fixed UUIDs (`00000000-…-0001`, `admin@acme.com`) but `seed_demo.py:71-90` seeds *different* users (`@demo.lab`, random `uuid4()`). `get_current_user` (`services/shared/db/deps.py:154`) does a real DB lookup on the token `sub` → `None` → 401.
- **Plus:** LIMS auth uses plaintext passwords + plaintext compare (`auth.py:146`); `/api/auth/me` is a stub (`auth.py:164`); three divergent `get_current_user` (shared vs lims-copy vs process_control's claims-only `app/auth.py:266`); scattered `'demo-token'` hardcodes reading wrong localStorage key `token` (`IonRunMonitor.tsx:208`, `WaferLotExplorer.tsx:105`, `CalibrationBadges.tsx:76`).

### Phase 1 prompt

```
Make authentication work end-to-end on /Users/vladimirantoine/Projects/SPECTRA-Lab so that a
single login lets the dashboard's authenticated API calls return 200 across analysis (8001),
lims (8002), and process_control (8003). Branch from main, one PR.

PART A — Backend: real, DB-backed login that issues tokens for users that actually exist.
1. Replace the hardcoded DEMO_USERS dict in services/lims/app/api/auth.py with a real DB-backed
   login: look up the User by email, verify the password with the existing hash util in
   services/shared (bcrypt/passlib — find it), and on success mint a JWT via the SHARED token
   helper services/shared/auth/jwt.py (NOT the local copy) so claims (sub, org, iss=spectra-lab,
   aud=spectra-lab-api) match what shared get_current_user validates. Remove plaintext password
   storage and the plaintext compare at auth.py:146.
2. Implement GET /api/auth/me for real (auth.py:164): validate the bearer token via shared
   get_current_user and return the live User (id, email, name, role, organization_id).
3. Reconcile the seed with login: edit seed_demo.py so the seeded users are the canonical login
   identities (stable, well-known emails + DETERMINISTIC org/user UUIDs, hashed passwords). Document
   the demo creds. The token `sub` issued at login MUST equal a seeded User.id.
4. Make seeding part of the boot flow: add a one-shot `seed` step (compose service or a `make`
   target invoked by `make dev-up`/init) that runs `seed_demo.py` AFTER `migrate`. A fresh
   `docker compose up` must yield a DB containing the login users.
5. Unify auth on process_control: make its ion/rtp/jobs routers accept the SAME shared token.
   Either switch services/process_control/app/auth.py:266 get_current_user to the shared
   implementation (DB lookup + is_active + RLS tenant pin), or make it validate the same claim
   shape (sub/org/iss/aud) and do a DB lookup. A LIMS-issued token must authorize process_control.
   Keep one JWT_SECRET across all three (compose already injects it).

PART B — Frontend: attach the token everywhere, consistently.
6. Make apps/web/src/lib/api-client.ts fetchAPI read the stored token (localStorage 'auth_tokens',
   same key useAuthStore writes at src/stores/useAuthStore.ts) and set Authorization: Bearer on
   every request, plus credentials handling. On 401, clear tokens and redirect to /login (mirror
   the behavior already in src/lib/api.ts getAuthHeader). Collapse the 3 divergent fetch patterns
   onto this one client.
7. Fix the bare STDF fetch() calls (dashboard/page.tsx, dashboard/stdf/page.tsx:198,
   dashboard/stdf/history/page.tsx:107, dashboard/stdf/history/[id]/page.tsx:189) to go through the
   auth-injecting client so they carry the bearer token.
8. Kill the hardcoded 'demo-token' / wrong-key reads in components/process-control/ion/IonRunMonitor.tsx:208,
   components/shared/WaferLotExplorer.tsx:105, components/shared/CalibrationBadges.tsx:76 (grep for
   "'demo-token'" and localStorage.getItem('token') across apps/web/src) — route them through the
   shared client.
9. Fix the env-var name mismatch: .env/.env.example define NEXT_PUBLIC_*_API_BASE_URL but
   api-client.ts reads NEXT_PUBLIC_*_API_URL. Pick ONE naming and make code + env agree.

Acceptance (must demonstrate, not assert):
- Start the stack (or the 3 backends + web natively), seed, then:
  curl -X POST localhost:8002/api/auth/login -d 'username=<seeded>&password=<seeded>' → 200 + tokens.
  Use that token: curl -H "Authorization: Bearer <t>" localhost:8001/api/v1/stdf/imports → 200 (not 401).
  Same token → localhost:8003/api/v1/equipment → 200. Same token → localhost:8002/api/samples → 200.
- In the browser at the dev URL: log in, load /dashboard, confirm the equipment/STDF/alarms cards
  populate with real data (no 401 in console, no CORS).
Report the exact curl outputs in the PR.
```

---

# Phase 2 — Backend truth: replace fabricated endpoints (P1, ~2 days)

> **Status: ✅ COMPLETE** (PRs #50–#54, #57, #58, #59, plus the enum sweep #60).
> All 7 items below landed with live verification + tests. Drive-by wins: a real
> predictive-maintenance failure estimator, and a full audit of the SQLAlchemy
> enum name-vs-value bug (`values_callable`) across oxidation/diffusion/cvd/
> calibration that was 500'ing create endpoints.

**Goal:** every endpoint that *looks* real returns genuine compute, or is honestly marked as not-yet-implemented (503/feature-flag) rather than silently fabricating.

**Gaps closed (each is an endpoint returning fake data today):**
- `services/process_control/app/api/endpoints.py:565` `POST /api/v1/vm/models/{id}/predict` returns `predictions: {}` ("deferred to Phase 6"). Wire it to the existing VM engines (`app/vm/ion_vm.py`, `app/vm/rtp_vm.py`).
- `services/process_control/app/vm/ion_vm.py:357,360` & `vm/rtp_vm.py:444-448` hardcode `confidence=0.85` + mock feature importance — either compute real confidence or stop labeling heuristics as "trained models".
- `services/analysis/app/api/v1/simulation/routers.py:237` `POST /api/v1/simulation/oxidation` fabricates a linear oxide profile + hardcoded Deal-Grove constants while a REAL `simulation/oxidation/deal_grove.py` sits unused. Wire the real model.
- `services/analysis/app/api/v1/simulation/routers.py:305` `POST /api/v1/simulation/calibrate` returns hardcoded `rmse=2.5, r²=0.98`.
- `services/analysis/app/routers/cvd.py:1030` `GET /tools/{id}/status` hardcodes `state:"IDLE"`; `cvd.py:719` websocket streams a hardcoded recipe (`# TODO: Load actual recipe`).
- `services/analysis/app/routers/predictive_maintenance.py` reads `predicted_failure_date`/`failure_probability` but nothing computes them — add a predictor (even a simple survival/threshold model) or flag the fields as estimates.
- `services/analysis/app/api/v1/ml/monitoring.py:100-111,353,428-431` synthesize telemetry with seeded `np.random`; `ml/explainability.py:583` returns an empty model list.
- `services/analysis/app/routers/spc.py:274,583,753` — SPC roll-ups exclude oxidation/ion/rtp series (only diffusion+CVD), silently undercounting. Add the missing process sources.

### Phase 2 prompt

```
Replace every fabricated-data backend endpoint in /Users/vladimirantoine/Projects/SPECTRA-Lab with
genuine compute, or mark it honestly unavailable. Branch from main, one PR per logical group is fine
(keep them green). For EACH item: implement real logic, add a unit test that proves it's no longer
constant, and remove the TODO/stub comment.

1. Virtual Metrology predict — services/process_control/app/api/endpoints.py:565. Wire
   POST /api/v1/vm/models/{id}/predict to the existing engines app/vm/ion_vm.py / app/vm/rtp_vm.py
   (dispatch by model/process kind). Return real predicted metrics + a real confidence, not {}.
   While there: in vm/ion_vm.py:357-363 and vm/rtp_vm.py:444-448 compute a real confidence
   (e.g. from residual variance / prediction interval) and real feature importances, or rename the
   surface to "heuristic estimate" and document that it is not a trained ML model.
2. Oxidation simulation — services/analysis/app/api/v1/simulation/routers.py:237. Replace the fake
   linear profile + hardcoded constants with the real Deal-Grove model already in
   services/analysis/app/simulation/oxidation/deal_grove.py. Return the physically-computed
   thickness vs time.
3. Calibration simulation — routers.py:305. Compute real rmse/r²/params from an actual fit instead
   of the hardcoded 2.5 / 0.98.
4. CVD tool status + recipe stream — services/analysis/app/routers/cvd.py:1030 (read real tool
   state from the cvd_* tables / controller) and cvd.py:719 (load the run's actual recipe from DB,
   not a hardcoded dict).
5. Predictive maintenance — services/analysis/app/routers/predictive_maintenance.py. Add a predictor
   that populates predicted_failure_date / failure_probability (a defensible threshold or
   survival/Weibull model over equipment_health/maintenance_events is fine). If a full model is out
   of scope, compute a simple but real risk score and label the field as an estimate — no silent nulls.
6. ML monitoring + explainability — services/analysis/app/api/v1/ml/monitoring.py (lines ~100-111,
   353, 428-431) and ml/explainability.py:583. Either read real model telemetry / registry
   (model_registry/ exists in the repo) or, if no real models are deployed, return an explicit
   "no models deployed" empty-but-honest response with a 200 and a clear flag — stop the seeded
   np.random synthesis that masquerades as live data.
7. SPC aggregation — services/analysis/app/routers/spc.py:274,583,753. Include oxidation, ion, and
   rtp series in the unified SPC parameters / dashboard / violations roll-ups (currently only
   diffusion + CVD). Add a test asserting all process sources appear.

Acceptance: for each endpoint, a unit test proves the output VARIES with input (not constant), and
the TODO/stub markers are gone. Run the relevant service test suites and report. Do not fabricate —
if something genuinely can't be made real now, return an explicit 503/feature-flag, not fake numbers.
```

---

# Phase 3 — Frontend wiring: kill the mock pages & fix the proxy (P1, ~3 days)

**Goal:** the ~47 mock pages either fetch real backend data or are explicitly labeled "demo/no backend yet". All proxy/URL mismatches fixed so no call 404s or trips CORS.

**Gaps closed:**
- **LIMS module (7 pages, all mock):** `dashboard/lims/{samples,custody,eln,signatures,sops,reports,fair-export}/page.tsx`. The `limsAPI` client exists (`api-client.ts`) but is imported by zero pages.
- **LIMS ELN path-shape mismatch:** frontend `/api/v1/lims/eln/entries` → proxy → `:8002/api/eln/entries`, but backend serves `/api/eln/*` with no `/entries`. Fix backend alias or client path (flagged in `next.config.js:77-85`).
- **Core data pages (4, mock):** `/samples`, `/results`, `/experiments`, `/data/export` (all `Math.random`/hardcoded).
- **Chemical pages 404 at proxy:** `bulk-analysis` calls `/api/sims`,`/api/rbs`,`/api/naa`,`/api/etch`; `surface-analysis` calls `/api/xps`,`/api/xrf`,`/api/simulator` — none have a rewrite (they're `/api/*` not `/api/v1/*`).
- **System pages (3, mock):** `/system/{users,instruments,settings}`.
- **ML pages bypass proxy** with absolute `http://localhost:8001` (`ab-testing`,`automl`,`explainability`,`monitoring`) → CORS-fragile; `vm-models`,`training`,`anomaly`,`forecast` are pure mock.
- **SPC backend split:** `lib/api/spc.ts` targets `:8001` but proxy + `SPCMonitoring.tsx` target `:8003`. Pick one.
- **Dead nav link** `/process-control/vm` (`AppSidebar.tsx:137`) → 404.
- **Optical/structural/most-electrical** pages delegate to mock `session5-10` components (these overlap Phase 4 — wire the ones whose backend exists; defer the rest to Phase 4).

### Phase 3 prompt

```
Wire the mock frontend pages in /Users/vladimirantoine/Projects/SPECTRA-Lab/apps/web to real
backends and fix every proxy/URL mismatch. Requires Phase 1 (auth) merged. Branch from main.
Use the auth-injecting api-client (post-Phase-1) for ALL calls — no absolute localhost URLs, no
bare fetch. Group into reviewable PRs by area.

1. LIMS module — wire all 7 pages (dashboard/lims/{samples,custody,eln,signatures,sops,reports,
   fair-export}/page.tsx) to limsAPI in src/lib/api-client.ts (it already has samples/custody/eln/
   signatures/sops/reports/export surfaces). Replace hardcoded arrays with useQuery/useMutation.
2. Fix the LIMS ELN path-shape mismatch: backend serves /api/eln/* (services/lims/app/api/eln.py)
   but the client calls /api/v1/lims/eln/entries. Either (a) add a backend alias route /api/eln/entries,
   or (b) change limsAPI.eln paths to match the real backend shape. Verify end-to-end through the
   next.config.js /api/v1/lims → :8002/api rewrite. Pick the option that needs the least surface change.
3. Core data pages — wire /samples (limsAPI.samples.list), /results, /experiments (analysis /runs),
   /data/export. Replace Math.random/hardcoded data with real queries. If a backing endpoint is
   genuinely missing, add a minimal real one in the appropriate service rather than faking the page.
4. Chemical analysis pages — bulk-analysis and surface-analysis call /api/sims,/api/rbs,/api/naa,
   /api/etch,/api/xps,/api/xrf,/api/simulator with NO rewrite. Find the real backend routes
   (services/analysis/app/api/chemical_routes.py and methods/chemical/*), normalize the paths to
   /api/v1/* , add the matching rewrites in apps/web/next.config.js, and point the pages at them.
5. ML pages — replace the absolute http://localhost:8001 base in ab-testing/automl/explainability/
   monitoring with the proxy-relative auth client. Wire vm-models/training/anomaly/forecast to the
   real ML endpoints from Phase 2 (or label them "no model deployed" honestly if Phase 2 left them
   empty-but-honest).
6. SPC split — reconcile lib/api/spc.ts (:8001) vs proxy/SPCMonitoring.tsx (:8003). Determine which
   service actually owns SPC (analysis spc.py is mounted at :8001; process_control also has spc via
   endpoints.py at :8003 — decide the canonical one), make all SPC callers + the rewrite agree, and
   wire /dashboard/spc to it.
7. System pages — wire /system/users (real users list from a backend admin endpoint; add one if
   missing), /system/instruments (processControlAPI.instruments.list — already real), /system/settings
   (persist to a real settings store or clearly mark read-only).
8. Fix the dead nav link AppSidebar.tsx:137 /process-control/vm → point to the real VM page
   (/dashboard/ml/vm-models) or create the route.
9. For any page whose backend genuinely does NOT exist yet, do NOT leave silent mock data — render a
   visible "Demo data — backend pending" banner so mock surfaces are honest.

Acceptance: every wired page shows real data after login; `npx tsc --noEmit` clean; no /api/* call
404s at the proxy (check the network tab / curl each new rewrite); no absolute-localhost fetches
remain (grep apps/web/src for 'localhost:80'). Report which pages are now WIRED vs explicitly DEMO.
```

---

# Phase 4 — Missing characterization methods (P2, ~2–3 days)

**Goal:** the electrical/optical/structural methods that are advertised but have no clean backend get real implementations + endpoints + wired UI.

**Gaps closed:**
- **Electrical methods with no clean implementation** (legacy files damaged, no twin): four-point-probe, hall-effect, dlts, solar-cell, iv-characterization. Their UI pages exist but render mock `session5/6` data.
- **Optical** (`uv-vis-nir`, `ftir`, `raman`, `ellipsometry`, `photoluminescence`) and **structural** (`xrd`, `microscopy`, `afm`, `sem`, `tem`) pages all delegate to mock `session7-10` components — no backend analytics exist.
- The reference algorithm intent for these lives in the quarantined `session6_advanced_modules.py` / `session7_*_analyzer.py` (moved to `docs/legacy-reference/` in Phase 0).

### Phase 4 prompt

```
Implement the missing characterization-method backends in /Users/vladimirantoine/Projects/SPECTRA-Lab
and wire their UI. These are advertised in the nav but have no clean backend today. Branch from main,
one PR per method family. Mirror the proven pattern from the existing clean modules
services/analysis/app/methods/electrical/{bjt.py,mosfet.py,cv_profiling_lite.py} +
routers/electrical.py (clean module + Pydantic schemas + _to_json_safe numpy→JSON helper + unit test).

Reference algorithm intent (do NOT import — these are damaged/dump files) lives in
docs/legacy-reference/ (session6_advanced_modules.py, session7_ftir_analyzer.py,
session7_uvvisnir_analyzer.py) — mine them for the physics, write clean implementations.

1. Electrical — write clean modules + endpoints for the five missing methods:
   - four_point_probe: sheet resistance / resistivity (correction factors), van der Pauw.
   - hall_effect: carrier type/density/mobility from Hall voltage + B field + thickness.
   - dlts: trap energy/concentration from capacitance transients.
   - solar_cell: Voc/Jsc/FF/efficiency from I-V, series/shunt resistance.
   - iv_characterization: generic diode/junction I-V (ideality, saturation current).
   Add each under routers/electrical.py (or a sibling router), with input validation guards like the
   BJT/MOSFET endpoints. Unit-test each with a known-answer fixture.
2. Optical — implement real analyzers (uv-vis-nir: bandgap via Tauc plot; ftir: peak/transmittance;
   raman: peak fit/shift; ellipsometry: n/k or thickness; photoluminescence: peak/FWHM). Add a new
   services/analysis/app/routers/optical.py mounted in main.py, with rewrites in next.config.js.
3. Structural — implement xrd (peak find, d-spacing via Bragg, phase hints) and microscopy/afm/sem/tem
   (image-stat / roughness metrics where a real computation is meaningful). Where an analysis genuinely
   requires raw instrument files the platform can't yet ingest, expose a real file-upload+parse
   endpoint rather than faking results.
4. Wire each method's frontend page (dashboard/electrical/*, dashboard/optical/*, dashboard/structural/*)
   to its new endpoint using the Phase-1 auth client, replacing the mock session components. Keep the
   existing interactive UI shells; just feed them real data.
5. Delete the now-replaced damaged legacy files (four_point_probe.py etc.) once clean twins exist, and
   remove them from the pyproject excludes.

Acceptance: each method has a clean compiling module, an endpoint returning input-varying results, a
known-answer unit test, a matching proxy rewrite, and a wired UI page. Report coverage per method.
```

---

# Phase 5 — Test, CI & infra hardening (P3, ~1.5 days)

**Goal:** the whole repo is verified by CI (backend all-services + frontend), tests collect cleanly, builds are reproducible, and the stack boots end-to-end from one command.

**Gaps closed:**
- CI `test` job runs only `services/analysis/tests/unit` (`ci.yml:87`). process_control/lims/shared never run in CI.
- process_control tests don't collect from repo root (20 errors) — `app`-package/rootdir collision (`pytest.ini` testpaths + bare `from app.X`). Run per-service or fix the path setup.
- Frontend: zero tests, zero CI (no vitest/jest, no typecheck job, no `next lint` in CI).
- `integration-test` is `continue-on-error: true` (`ci.yml:153`) and only covers analysis.
- Coverage gate quietly lowered to 40% (`pytest.ini --cov-fail-under=40`).
- No dependency pinning / lockfile (`requirements.txt` all `>=`).
- Web container networking: compose web on `:3012`, `localhost` in rewrites/login won't resolve inside the container; `web` doesn't `depends_on` process_control; `NEXT_PUBLIC_PROCESS_CONTROL_*` unset in compose.
- RLS not enforced on writes: EquipmentManager / Celery writers insert tenant rows with no `set_session_tenant` → fail-closed under RLS.
- `init_db.py` hardcodes port 5433 + bypasses Alembic (`create_all`) — drift foot-gun vs compose 5435.

### Phase 5 prompt

```
Harden tests, CI, and infra on /Users/vladimirantoine/Projects/SPECTRA-Lab so the whole platform is
verified and boots end-to-end from one command. Branch from main, one PR.

TESTS/CI:
1. Make CI run ALL service test suites, not just analysis. Update .github/workflows/ci.yml `test` job
   to run process_control, lims, and shared tests too. To dodge the app-package/rootdir collision,
   run pytest per-service (cd into each service dir) or give each service a distinct top-level package
   / configure rootdir+consttest paths. Prove `pytest` collects with ZERO errors for every service.
2. Add a frontend CI job: setup-node, npm ci in apps/web, run `next lint` + `npx tsc --noEmit` +
   (new) a minimal vitest suite. Add vitest to apps/web with at least smoke tests for the auth client
   (token attaching) and 2-3 wired pages (render + fetch mocked).
3. Make integration-test real: remove continue-on-error (ci.yml:153) once it passes, or scope it to
   the suites that genuinely pass and gate on them. Restore the coverage target from 40% toward the
   stated 70% (pytest.ini) incrementally — set it to the current real number and ratchet up.
4. Pin dependencies: produce a lockfile (pip-compile from requirements.in, or pin requirements.txt to
   exact versions). Resolve the python-jose vs PyJWT split definitively.

INFRA:
5. Fix web-container networking: in docker-compose.yml the web service must reach backends by SERVICE
   NAME, not localhost (analysis:8001, lims:8002, process_control:8003). Set NEXT_PUBLIC_* / rewrite
   destinations accordingly for the container case (keep localhost for native host dev via env), add
   process_control to web's depends_on, and reconcile the web port (3012 compose vs 3000/3011 dev).
6. RLS on writes: wire set_session_tenant (services/shared/tenancy/session.py) into the EquipmentManager
   and Celery task writers so tenant-scoped INSERTs run with the org GUC set (use with_admin_tenancy or
   an explicit tenant context). Add a test that an event/alarm insert is visible under RLS.
7. Fix init_db.py: align its port to compose (5435) and stop bypassing Alembic — either delete it in
   favor of `alembic upgrade head`, or make it call Alembic. Remove the create_all drift foot-gun.
8. Make `make dev-up` (or a documented single command) bring up the FULL working stack — migrate, seed
   (Phase 1), all backends, web — and add a smoke test that logs in and hits one endpoint per service.

Acceptance: CI runs and passes all-service backend tests + frontend lint/typecheck/vitest; integration
gates for real; deps pinned; `make dev-up` yields a stack where login→authenticated call works for all
three services; RLS-write test passes. Report the new CI job matrix.
```

---

## Effort & priority summary

| Phase | Theme | Severity | Rough size | Depends on |
|---|---|---|---|---|
| 0 | Foundation cleanup | P3 | 0.5 d | — |
| 1 | **Auth keystone** | **P0** | 1.5 d | 0 |
| 2 | Backend truth (de-fake endpoints) | P1 | 2 d | 0 (verify after 1) |
| 3 | Frontend wiring + proxy | P1 | 3 d | 1, 2 |
| 4 | Missing methods | P2 | 2–3 d | 0 |
| 5 | Test/CI/infra harden | P3 | 1.5 d | all |

**Total: ~10–12 focused days.** Phase 1 is the unlock — do 0 then 1 first; nothing downstream is verifiable until login works.

## Cross-cutting working agreements
- **One-branch policy on origin**: merge the current branch before opening the next PR.
- **No fabricated data, ever**: if a real implementation is out of scope, return an explicit 503 / "demo data" banner — never silent fakes. (This is the platform's #1 systemic flaw.)
- **Prove, don't assert**: every backend fix ships a test showing the output varies with input; every auth/wiring fix ships a curl/network-tab demonstration.
- **Lint parity**: local black/ruff pinned == CI (Phase 0) to end the vintage-skew churn.

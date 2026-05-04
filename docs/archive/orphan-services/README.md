# Archived orphan services (Session 2.5, 2026-05-02)

Two directories that lived under `services/` but didn't qualify as services and weren't in any wiring path. Moved here so the active `services/` tree only contains real services (each with `main.py` + `Dockerfile` and an entry in `docker-compose.yml`) plus `services/shared/`.

The build-plan acceptance criterion for Session 2.5 was:

> Every directory under services/ either has a main.py and a Dockerfile and is in docker-compose, or it lives under services/shared/.

Neither of these met that bar.

## `instruments/` — VISA/SCPI driver framework (unparseable)

**Why it's archived**: zero internal callers, no `main.py`, no `Dockerfile`, and **every Python file has Unicode smart-quote contamination** (`"""` rendered as `“””`) that prevents Python from parsing them. Same disease that took out the original Makefile in Session 1.4, but worse — instruments was never repaired. As-is, importing any module raises `SyntaxError: invalid character '“' (U+201C)`.

**What's there** (~2700 lines across 5 files):

- `app/drivers/core/connection.py` — VISA resource management, SCPI command builder/parser, connection pooling, retry logic.
- `app/drivers/core/plugin_manager.py` — Driver plugin registration scaffolding.
- `app/drivers/builtin/keithley_2400.py` — Keithley 24xx SourceMeter driver: I-V sweeps, four-wire sensing, compliance limiting, pulse measurements.
- `app/drivers/builtin/oceanoptics_spectrometer.py` — OceanOptics spectrometer driver.
- `app/models/__init__.py` — A separate set of SQLAlchemy ORM models that overlap with `services/shared/db/models.py`. Don't merge these in without an audit — the canonical models are in shared/.

**Future use**: when Phase 7+ work needs a real hardware-integration story (replacing the HIL simulators in `services/process_control/app/simulators/` with actual instrument drivers), the architecture sketched here is reasonable. To revive:

1. Run a smart-quote sweep across the tree: `find . -type f -name "*.py" -exec sed -i '' 's/"""/"""/g; s/"""/"""/g' {} +` (note: those are *visually* the same characters but the source has U+201C/U+201D, the destination is plain ASCII U+0022). Better yet, ask whatever editor was used to save with proper UTF-8 quote handling.
2. Audit imports — many will be stale or pre-Phase-1-cleanup paths.
3. Decide whether to wire it as a service (with main.py + Dockerfile) or as a library under `services/shared/drivers/`. Most of the code is library-shaped (no FastAPI surface), so the latter is probably right.
4. Reconcile `app/models/__init__.py` against `services/shared/db/models.py` — pick one canonical schema.

## `platform/` — Session 16 hardening doc-as-code (806 lines)

**Why it's archived**: a single 806-line file (`app/core/session16_hardening_pilot_implementation.py`) that mashes together cache management, security helpers (PBKDF2 / Fernet), Prometheus metrics scaffolding, and a load-test harness. No `main.py`, no `Dockerfile`, no `docker-compose` entry. Zero internal callers. Looks like a session deliverable that was committed as a single reference module rather than wired into anything.

**Future use**: the functionality already exists in proper homes elsewhere — `services/analysis/app/core/` has cache + monitoring helpers, the Phase 5 observability work owns Prometheus wiring, and the load-test harness should live in `tests/load/` or `scripts/`. If anything in this file turns out to be load-bearing, harvest the relevant function and put it where it belongs; don't re-add the monolithic file.

## Frontend api-client cleanup (same session)

`apps/web/src/lib/api-client.ts` had stale entries for these:

```ts
instruments: process.env.NEXT_PUBLIC_INSTRUMENTS_API_URL || 'http://localhost:8003',
platform:    process.env.NEXT_PUBLIC_PLATFORM_API_URL    || 'http://localhost:8004',
```

The `instruments` URL (port 8003) collided with `process_control` after Session 2.2. Both entries had zero callers anywhere in `apps/web/src/`. Removed in Session 2.5 to prevent future confusion.

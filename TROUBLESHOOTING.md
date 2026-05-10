# SPECTRA-Lab Local Development Reference

> This file is being maintained incrementally. The bulk of the content below
> is a snapshot from 2025-11-17 and may have drifted. The **Quick Reference**
> and **DATABASE_URL is required** sections at the top of this file are
> authoritative; the rest is scheduled for a full rewrite in a later session.

---

## Quick Reference

**Canonical local-dev DATABASE_URL** (set this in your shell or `.env`):

```
postgresql+psycopg://spectra:spectra@localhost:5435/spectra
```

**Canonical ports** (per `docker-compose.yml`):

| Service | Host port | URL |
|---|---|---|
| Postgres | 5435 | `localhost:5435` |
| Redis | 6381 | `localhost:6381` |
| Analysis API | 8001 | http://localhost:8001 |
| LIMS API | 8002 | http://localhost:8002 |
| Process Control API | 8003 | http://localhost:8003 |
| Web (Next.js) | 3012 | http://localhost:3012 |
| MinIO | 9000 / 9001 | http://localhost:9000 / http://localhost:9001 |
| Prometheus | 9090 | http://localhost:9090 |
| Grafana | 3001 | http://localhost:3001 (admin / admin) |

## DATABASE_URL is required

As of Session 1.3, all backend services and Alembic migrations **require**
`DATABASE_URL` to be set. The previous behavior — silently falling back to
`localhost:5433` — has been removed because (a) the actual port is 5435, not
5433, and (b) silent defaults cause connections to the wrong DB.

**If you see `RuntimeError: DATABASE_URL is required`:**

```bash
export DATABASE_URL="postgresql+psycopg://spectra:spectra@localhost:5435/spectra"
```

For Docker-compose, `DATABASE_URL` is wired in the compose env block —
no manual export needed when running via `docker compose up`.

## Schema is owned by Alembic, not by the application

The `init_database` startup hook that called `Base.metadata.create_all()`
was removed in Session 1.3. Schema changes happen exclusively via Alembic
migrations:

```bash
make migrate    # apply latest migrations
```

If a service starts and the schema is missing or stale, the service starts
in **degraded mode** and the `/health` endpoint reports unhealthy — fix it
by running migrations, not by restarting the service.

## Docker is broken? Try the native fallback

If Docker Desktop is wedged, the daemon is unresponsive, or you've hit a build-cache I/O error mid-session, you don't have to fight the container layer. The repo ships a complete native (Homebrew-based) dev path as Plan B. Bring it up in ~30 seconds:

```bash
brew bundle install        # one-time; reads the repo-root Brewfile
make dev-native-up         # starts native Postgres (5432) + Redis (6379)
make venv-analysis         # creates .venv-analysis with uv
make serve-analysis        # uvicorn on http://localhost:8001
```

Same pattern for `lims` and `process_control`, plus `make serve-web` for the frontend. The native path uses Postgres on 5432 and Redis on 6379 (Homebrew defaults) so it doesn't collide with the Docker stack on 5435 / 6381 — both can be installed simultaneously.

Full when/how-to-switch story: [`docs/dev-native.md`](docs/dev-native.md).

What native mode does NOT cover: Celery worker, MinIO, Prometheus, Grafana. If your task touches any of those, fix Docker (or switch to colima — see `docs/dev-native.md`).

## Bringing up the stack from a fresh checkout

As of Session 1.5, image builds and service boot work from a clean clone.
The four blockers that 1.5 owned are fixed (missing `apps/web/Dockerfile`,
broken `services/lims/Dockerfile` build context, missing analysis
dependencies, broken Alembic revision chain). Use the build-only smoke
test:

```bash
export DATABASE_URL="postgresql+psycopg://spectra:spectra@localhost:5435/spectra"
make smoke-test-build
```

`make smoke-test-build` does:
1. `docker compose up -d db redis analysis lims web`
2. Waits for Postgres health.
3. Probes `/health` on each service (60-second budget each). On failure,
   dumps the last 50 lines of the failing container's logs.

It does **not** run migrations — see `make smoke-test` for the full target.

### Migration history (Session 3.1, 2026-05-09)

Through Sessions 1.5–2.5 the build plan tracked a known migration drift
in 0002–0005 that caused `alembic upgrade head` against a fresh DB to
fail with `DuplicateColumn`/`DuplicateObject` errors. Session 3.1 fixed
the chain in place (no squash, no rewrite — just resolved each
conflict):

- `0002`: changed three `add_column`s on `spc_series` (chart_type,
  control_limits, rules), one on `spc_points` (run_id), and three on
  `spc_alerts` (alert_type, acknowledged_by, acknowledged_at) to be
  `alter_column` calls or removed them entirely, since 0001 already
  created those columns. Net schema is identical to 0002's intent.
- `0003`: was trying to `add_column` to cvd_recipes / cvd_results /
  cvd_process_modes which 0004 creates. 0004 already declares those
  columns inline. 0003 narrowed to creating just the two enums
  (`stress_type_enum`, `adhesion_class_enum`) that 0004 references.
- `0004`: fixed `create_type=True` → `False` on local enum vars and
  switched four inline `sa.Enum(...)` to `postgresql.ENUM(...,
  create_type=False)` so `create_table` doesn't try to recreate types.
- `0005`: dropped the duplicate `op.create_index('ix_audit_logs_action',
  ...)` that conflicted with `index=True` on the column declaration.

Verified: `alembic upgrade head` against a fresh DB succeeds.
`alembic downgrade base && alembic upgrade head` round-trips cleanly.
`make smoke-test` is now the full regression target (no longer the
"expected to fail" landmine it used to be).

### Coverage gaps in both smoke tests

- **Celery workers and Flower** — peripheral to user-facing health.
- **MinIO, Prometheus, Grafana** — provisioned but not yet integrated
  with the application code (Phases 5 and 6).

### Port collisions

SPECTRA's needs: 5435, 6381, 8001, 8002, 3012, 9000, 9001, 9090, 3001,
5555. The `synapse-medical-ai-platform` stack on this machine uses 8001
and 8002; stop `synapse-imaging-svc` and `synapse-ml-svc` before running
`make smoke-test-build`.

### First-time build

The `analysis` image installs ~250 packages including torch, transformers,
prophet, and CUDA runtime — expect 2–3 minutes on a warm pip cache, longer
on cold. The lims and web images build in seconds.

---

## 🚀 Currently Running Services

### ✅ **Frontend (Next.js)**
- **URL:** http://localhost:3002
- **Status:** ✅ RUNNING
- **Description:** Main SPECTRA-Lab web interface
- **Pages Available:**
  - CVD Workspace: http://localhost:3002/cvd/workspace
  - CVD Recipes: http://localhost:3002/cvd/recipes
  - CVD Process Modes: http://localhost:3002/cvd/process-modes
  - CVD Equipment: http://localhost:3002/cvd/equipment
  - CVD SPC: http://localhost:3002/cvd/spc
  - Dashboard: http://localhost:3002/dashboard
  - Manufacturing: http://localhost:3002/dashboard/manufacturing/diffusion

### ✅ **Database (PostgreSQL)**
- **Host:** localhost
- **Port:** 5435
- **Database:** spectra
- **Username:** spectra
- **Password:** spectra
- **Status:** ✅ RUNNING (Docker container)
- **Connection String:** `postgresql://spectra:spectra@localhost:5435/spectra`

### ✅ **Redis**
- **Host:** localhost
- **Port:** 6381
- **Status:** ✅ RUNNING (Docker container)

### ✅ **Backend API (FastAPI)**
- **URL:** http://localhost:8001
- **Status:** ✅ RUNNING
- **API Docs:** http://localhost:8001/docs
- **Health Check:** http://localhost:8001/health
- **Fixed Issues:**
  - ✅ Celery app configuration fixed
  - ✅ PVD module schemas added
  - ✅ Authentication module created

---

## 📊 Data Available

The database is already seeded with data:

### **CVD Data:**
- ✅ 9 CVD runs
- ✅ 4 process modes
- ✅ Multiple recipes
- ✅ Telemetry data

### **Diffusion Data:**
- ✅ 4 furnaces
- ✅ 5 recipes
- ✅ 14 runs (12 completed, 1 running, 1 queued)
- ✅ 360 telemetry points
- ✅ 15 wafer results
- ✅ 3 SPC series

---

## 🔧 How to Access

### **1. Open Frontend:**
```
http://localhost:3002
```

### **2. Navigate to Pages:**

**CVD Pages:**
- http://localhost:3002/cvd/workspace - Main CVD workspace
- http://localhost:3002/cvd/recipes - Recipe management
- http://localhost:3002/cvd/process-modes - Process modes
- http://localhost:3002/cvd/equipment - Equipment overview
- http://localhost:3002/cvd/spc - Statistical Process Control

**Manufacturing:**
- http://localhost:3002/dashboard/manufacturing/diffusion - Diffusion MES

**Main Dashboard:**
- http://localhost:3002/dashboard - Overview dashboard

---

## ⚠️ Known Issues

### **Backend Not Starting:**

The backend analysis service has import errors that need to be fixed:

1. **Missing Celery App Configuration**
   - File: `services/analysis/app/tasks/celery_app.py`
   - Issue: Missing `app` export

2. **Import Errors**
   - Some modules trying to import from non-existent paths
   - Dependencies conflict between sync and async database drivers

### **Workarounds:**

**Option 1: View Frontend Only (Current State)**
- Frontend is running and can display UI
- No live data from backend yet
- Can see page layouts and components

**Option 2: Fix Backend Imports**
- Need to fix celery_app.py
- Need to resolve import conflicts
- Then restart backend service

---

## 🔨 Quick Start Commands

### **Start Database:**
```bash
cd /Users/vladimirantoine/SPECTRA\ LAB/SPECTRA-Lab
docker compose up -d db redis
```

### **Start Frontend:**
```bash
cd /Users/vladimirantoine/SPECTRA\ LAB/SPECTRA-Lab/apps/web
export PATH="$HOME/.nvm/versions/node/v20.19.4/bin:$PATH"
npm run dev
```

### **Start Backend (after fixes):**
```bash
cd /Users/vladimirantoine/SPECTRA\ LAB/SPECTRA-Lab/services/analysis
export DATABASE_URL="postgresql+psycopg://spectra:spectra@localhost:5435/spectra"
export PYTHONPATH="/Users/vladimirantoine/SPECTRA LAB/SPECTRA-Lab/services/shared:$PYTHONPATH"
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

---

## 📱 What You Can See Now

### **Frontend Interface:**
✅ All page layouts
✅ Component designs
✅ Navigation
✅ UI/UX elements

### **Backend Integration:**
✅ Live data loading
✅ API calls working
✅ Real-time telemetry
✅ Chart data updates
✅ All modules accessible (CVD, Diffusion, PVD, CMP)

---

## 🔍 Services Status Summary

| Service | Port | Status | URL |
|---------|------|--------|-----|
| **Frontend** | 3002 | ✅ Running | http://localhost:3002 |
| **Backend API** | 8001 | ✅ Running | http://localhost:8001 |
| **Database** | 5435 | ✅ Running | localhost:5435 |
| **Redis** | 6381 | ✅ Running | localhost:6381 |

---

## ✅ Completed Backend Fixes

1. **Fixed Celery App Import:**
   - Added `app` alias export in `services/analysis/app/tasks/celery_app.py`
   - Updated `__init__.py` to export both `celery_app` and `app`
   - Updated Redis port to 6381 to match running container

2. **Added Missing PVD Schemas:**
   - Created `RunListItem` schema for list views
   - Added `IngestionStatsResponse` for data ingestion
   - Added `FaultClassifierTrainingResponse` for ML training
   - Added `FaultLikelihoodResponse` for fault predictions

3. **Created Authentication Module:**
   - Created `spectra/core/auth.py` with JWT authentication
   - Implemented role-based access control (RBAC)
   - Added permissions for PVD and CMP modules

4. **Backend Successfully Started:**
   - Running on http://localhost:8001
   - All API endpoints accessible
   - Serving data from database

---

## 📝 Current URLs

**Frontend (Working):**
- Main: http://localhost:3002
- CVD Workspace: http://localhost:3002/cvd/workspace
- Diffusion MES: http://localhost:3002/dashboard/manufacturing/diffusion

**Backend (Working):**
- API Docs: http://localhost:8001/docs
- Health Check: http://localhost:8001/health
- CVD API: http://localhost:8001/api/v1/cvd/*
- Diffusion API: http://localhost:8001/api/v1/diffusion/*
- PVD API: http://localhost:8001/api/v1/pvd/*
- CMP API: http://localhost:8001/api/v1/cmp/*

**Database (Running):**
- Connection: postgresql://spectra:spectra@localhost:5435/spectra

---

**Status:** ✅ **FULLY OPERATIONAL** - All services running successfully!

**Access Points:**
- Frontend: http://localhost:3002
- Backend API: http://localhost:8001
- API Documentation: http://localhost:8001/docs

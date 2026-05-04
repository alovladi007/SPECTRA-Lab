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
| Process Control API | 8003 | http://localhost:8003 (runs locally; not yet in compose) |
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

It does **not** run migrations — see "Migration drift" below.

### Migration drift (blocks `make smoke-test` until Phase 3)

`make smoke-test` is the eventual full target that includes
`alembic upgrade head` after the build smoke test. As of 2026-05-01 it is
expected to fail on migration `0002_process_control_tables`:

```
psycopg.errors.DuplicateColumn:
column "chart_type" of relation "spc_series" already exists
```

Migration `0001_initial_schema` line 395 already creates `spc_series.chart_type`
as `VARCHAR(50)`. Migration `0002` line 25 then tries to add the same
column again as `VARCHAR(20)` with a `server_default`. There are ~18
similar `add_column` calls in 0002 against tables that 0001 already
created with most/all of those columns.

This is genuine schema/migration drift — left over from when the analysis
service used `Base.metadata.create_all` on startup, which got the schema
ahead of where alembic thought it was. Phase 3 / Session 3.1 owns fixing
this (it is the "schema audit" session of the build plan).

Until 3.1 lands, do not run `alembic upgrade head` against a fresh DB.
Use `make smoke-test-build` for regression testing.

### Coverage gaps in both smoke tests

- **`process_control`** — Session 2.2 will add it to docker-compose.yml.
  For now, the service runs locally only.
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

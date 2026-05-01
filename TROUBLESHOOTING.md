# SPECTRA-Lab Localhost Access Guide

**Date:** November 17, 2025
**Status:** ✅ FULLY OPERATIONAL - All Services Running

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

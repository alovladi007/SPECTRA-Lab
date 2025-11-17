# SPECTRA-Lab Localhost Access Guide

**Date:** November 16, 2025
**Status:** Partial - Frontend Running, Backend Needs Fixes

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

### ❌ **Backend API (FastAPI)**
- **URL:** http://localhost:8001
- **Status:** ❌ NOT RUNNING (import errors need fixing)
- **Issues:**
  - Missing celery_app configuration
  - Some dependency issues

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

### **What Needs Backend:**
❌ Live data loading
❌ API calls
❌ Real-time telemetry
❌ Chart data updates

---

## 🔍 Services Status Summary

| Service | Port | Status | URL |
|---------|------|--------|-----|
| **Frontend** | 3002 | ✅ Running | http://localhost:3002 |
| **Backend API** | 8001 | ❌ Error | http://localhost:8001 |
| **Database** | 5435 | ✅ Running | localhost:5435 |
| **Redis** | 6381 | ✅ Running | localhost:6381 |

---

## 🎯 Next Steps to Get Backend Working

1. **Fix Celery App Import:**
   ```python
   # File: services/analysis/app/tasks/celery_app.py
   # Need to ensure 'app' is properly exported
   ```

2. **Fix Diffusion Tasks Import:**
   ```python
   # File: services/analysis/app/tasks/diffusion_tasks.py
   # Fix the celery_app import
   ```

3. **Restart Backend:**
   ```bash
   python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
   ```

---

## 📝 Current URLs

**Frontend (Working):**
- Main: http://localhost:3002
- CVD Workspace: http://localhost:3002/cvd/workspace
- Diffusion MES: http://localhost:3002/dashboard/manufacturing/diffusion

**Backend (Needs Fixing):**
- API Docs: http://localhost:8001/docs (not accessible yet)
- CVD API: http://localhost:8001/api/v1/cvd/* (not accessible yet)
- Diffusion API: http://localhost:8001/api/v1/diffusion/* (not accessible yet)

**Database (Running):**
- Connection: postgresql://spectra:spectra@localhost:5435/spectra

---

**Status:** Frontend is running and accessible at http://localhost:3002
**Note:** Backend needs import fixes before it can serve data to the frontend

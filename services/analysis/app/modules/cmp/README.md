# CMP Process Analytics Module

## Overview

The **Chemical Mechanical Planarization (CMP) Process Analytics Module** is a comprehensive, production-ready component of the SPECTRA platform designed to monitor, analyze, and optimize CMP planarization processes for semiconductor manufacturing.

### Key Capabilities

✅ **Complete Equipment Modeling** - Tools, platens, heads, zones, and consumables tracking
✅ **Preston Equation Modeling** - Material removal rate prediction (MRR = k·P·V)
✅ **DOE & Response Surfaces** - Design of experiments with automated modeling
✅ **Statistical Process Control** - Western Electric rules, Cpk analysis, drift detection
✅ **Machine Learning** - Anomaly detection using Isolation Forest
✅ **Multi-Objective Optimization** - Recipe and zonal pressure optimization
✅ **FDC Integration** - In-situ sensor data analysis
✅ **Production-Ready REST API** - Complete FastAPI implementation with auth

---

## Quick Start

### Installation

```bash
# Install dependencies (included in SPECTRA platform)
pip install fastapi sqlalchemy pandas numpy scikit-learn scipy

# Initialize database
from spectra.core.database import init_db
init_db()
```

### Basic Usage

```python
from spectra.core.database import SessionLocal
from spectra.modules.cmp import services

# Create session
db = SessionLocal()

# Ingest run data
services.ingest_run_log_csv("data/cmp_runs.csv", db)
services.ingest_metrology_pre_csv("data/pre_cmp.csv", db)
services.ingest_metrology_post_csv("data/post_cmp.csv", db)

# Get run analytics
summary = services.get_cmp_run_summary(run_id=1, session=db)
print(f"Mean removal: {summary['metrics']['mean_removal_nm']} nm")
print(f"WIWNU: {summary['metrics']['mean_wiwnu_percent']}%")

# Optimize recipe
result = services.optimize_recipe(
    layer_type="ILD",
    target_removal_nm=500.0,
    constraints={"max_wiwnu_percent": 3.0},
    session=db
)
print(f"Suggested pressure: {result['suggested_pressure_psi']} psi")
```

---

## Architecture

### Module Structure

```
spectra/modules/cmp/
├── __init__.py              # Package initialization
├── models.py                # SQLAlchemy ORM (21 models)
├── schemas.py               # Pydantic API models
├── config.py                # Configuration & defaults
├── ingestion.py             # CSV parsers
├── analytics.py             # Metrics & Preston modeling
├── fdc_timeseries.py        # FDC feature extraction
├── doe.py                   # DOE planning & response surfaces
├── models_ml.py             # Anomaly detection
├── optimization.py          # Recipe & zone optimization
├── services.py              # Business logic layer
├── routers.py               # FastAPI endpoints
├── examples/                # Sample CSV files
│   ├── cmp_run_logs.csv
│   ├── cmp_metrology_pre.csv
│   ├── cmp_metrology_post.csv
│   ├── cmp_consumables.csv
│   ├── cmp_fdc_traces.csv
│   └── cmp_spc_config.json
└── README.md                # This file
```

### Data Model

**Equipment Hierarchy:**
```
CMPTool (1) ──< (N) CMPPlaten
                     │
                     ├──< (N) CMPHead ──< (N) CMPHeadZone
                     └──< (N) CMPPad
```

**Process Flow:**
```
CMPRecipe (with zone params)
    ↓
CMPRun (actual execution)
    ↓
CMPRunWafer (per-wafer results)
    ↓
CMPRunSiteMeasurement (site-level metrology)
```

**21 Total Models:**
- Equipment: CMPTool, CMPPlaten, CMPHead, CMPHeadZone
- Consumables: CMPSlurry, CMPPad, CMPConditioner, CMPConsumableUsage
- Recipes: CMPRecipe, CMPRecipeZoneParam
- Runs: CMPRun, CMPRunWafer, CMPRunSiteMeasurement
- FDC: CMPFdcTrace
- DOE: CMPDoePlan, CMPDoeRun
- Models: CMPPrestonModel, CMPResponseSurfaceModel
- SPC: CMPSPCConfig

---

## Features

### 1. Data Ingestion

Ingest data from multiple CSV sources with automatic equipment/consumable creation:

```bash
curl -X POST "http://localhost:8001/api/cmp/ingest/run-logs" \
     -H "Content-Type: application/json" \
     -d '{"file_path": "examples/cmp_run_logs.csv"}'
```

**Supported CSV Formats:**
- Run logs with JSON-encoded zone parameters
- Pre/post-CMP metrology with site coordinates
- Consumables (slurries, pads, conditioners)
- FDC traces with time-series data

### 2. Analytics

**Wafer-Level Metrics:**
- Mean/std/min/max removal
- WIWNU (Within-Wafer Non-Uniformity)
- Dishing and erosion
- Defect statistics

**Run-Level Aggregation:**
```python
metrics = services.get_cmp_run_summary(run_id, db)
# Returns: removal, WIWNU, dishing, erosion, defects, SPC status, anomaly score
```

### 3. Preston Modeling

Fit MRR models: **MRR = k · P · V + intercept**

```python
result = services.train_preston_model(
    tool_id=1,
    platen_id=1,
    layer_type="ILD",
    session=db
)

print(f"Preston k: {result['k_coeff']}")
print(f"R²: {result['r2']}")
```

**Prediction:**
```python
prediction = services.predict_mrr(recipe_id=5, session=db)
print(f"Predicted MRR: {prediction['predicted_mrr_nm_per_min']} nm/min")
```

### 4. Statistical Process Control

**SPC Charts with Western Electric Rules:**
```python
spc_data = services.get_spc_chart(
    metric_name="removal_nm",
    tool_id=1,
    platen_id=1,
    layer_type="ILD",
    session=db,
    window=50
)

print(f"Cpk: {spc_data['cpk']}")
print(f"Violations: {len(spc_data['violations'])}")
```

**Configurable Limits:**
```python
config = services.create_or_update_cmp_spc_config(
    session=db,
    tool_id=1,
    platen_id=1,
    metric_name="removal_nm",
    layer_type="ILD",
    config_params={"window_size": 50},
    nominal_value=500.0  # Auto-calculate ±tolerance
)
```

### 5. Design of Experiments

**Create DOE Plan:**
```python
factors = {
    "pressure_psi": [2.5, 3.0, 3.5],
    "platen_speed_rpm": [50, 60, 70],
    "slurry_flow_sccm": [140, 160, 180]
}

result = services.create_doe_plan(
    name="ILD_Optimization_DOE",
    layer_type="ILD",
    factors=factors,
    design_type="full_factorial",
    session=db
)

print(f"Runs planned: {result['n_runs_planned']}")  # 27 runs (3³)
```

**Fit Response Surface:**
```python
model = services.train_response_surface(
    doe_plan_id=1,
    target_metric="wiwnu_percent",
    session=db,
    model_type="rf"  # or "linear", "gbm"
)

print(f"R² (validation): {model['r2_val']}")
```

### 6. Optimization

**Recipe Optimization:**
```python
result = services.optimize_recipe(
    layer_type="Cu_bulk",
    target_removal_nm=800.0,
    constraints={
        "max_wiwnu_percent": 4.0,
        "max_dishing_nm": 100.0,
        "max_polish_time_s": 120.0
    },
    session=db
)

print(f"Suggested pressure: {result['suggested_pressure_psi']:.2f} psi")
print(f"Suggested speed: {result['suggested_platen_speed_rpm']:.1f} rpm")
print(f"Predicted WIWNU: {result['predicted_wiwnu_percent']:.2f}%")
```

**Zone Pressure Optimization:**
```python
result = services.optimize_zones(
    recipe_id=10,
    session=db,
    target_wiwnu_percent=2.0
)

print("Original pressures:", result['original_zone_pressures'])
print("Optimized pressures:", result['optimized_zone_pressures'])
print(f"Improvement: {result['improvement_percent']:.1f}%")
```

### 7. Machine Learning

**Anomaly Detection:**
```python
# Train detector
train_result = services.train_anomaly_model(db, min_samples=30)
print(f"Model trained with {train_result['n_samples']} samples")

# Predict for a run
anomaly = services.predict_anomaly(run_id=42, session=db)
print(f"Anomaly probability: {anomaly['anomaly_probability']:.1%}")
print(f"Is anomaly: {anomaly['is_anomaly']}")
```

### 8. FDC Analysis

**Extract Features from Sensor Data:**
```python
features = services.extract_fdc_features(run_id=5, session=db)

print(features)
# {
#     'friction_mean': 0.45,
#     'friction_std': 0.03,
#     'motor_current_mean': 3.4,
#     'motor_current_spectral_energy': 125.3,
#     ...
# }
```

---

## API Reference

### Complete Endpoint List

| Method | Endpoint | Description |
|--------|----------|-------------|
| **Ingestion** |
| POST | `/api/cmp/ingest/run-logs` | Upload run log CSV |
| POST | `/api/cmp/ingest/metrology-pre` | Upload pre-CMP metrology |
| POST | `/api/cmp/ingest/metrology-post` | Upload post-CMP metrology |
| POST | `/api/cmp/ingest/consumables` | Upload consumables data |
| POST | `/api/cmp/ingest/fdc` | Upload FDC traces |
| **Analytics** |
| GET | `/api/cmp/runs/{run_id}/summary` | Get comprehensive run summary |
| GET | `/api/cmp/layers/{layer_type}/dashboard` | Get layer dashboard data |
| GET | `/api/cmp/runs/{run_id}/anomaly-score` | Get anomaly score |
| **SPC** |
| POST | `/api/cmp/spc/config` | Create SPC configuration |
| GET | `/api/cmp/spc/config/{tool}/{platen}/{layer}/{metric}` | Get SPC config |
| GET | `/api/cmp/spc/{tool}/{platen}/{layer}/{metric}` | Get SPC chart |
| **Modeling** |
| POST | `/api/cmp/models/preston/train` | Train Preston model |
| POST | `/api/cmp/models/response-surface/train` | Train response surface |
| POST | `/api/cmp/models/anomaly/train` | Train anomaly detector |
| POST | `/api/cmp/models/mrr/predict` | Predict MRR |
| **Optimization** |
| POST | `/api/cmp/optimize/recipe` | Optimize recipe parameters |
| POST | `/api/cmp/optimize/zone-pressures` | Optimize zone pressures |
| **DOE** |
| POST | `/api/cmp/doe/plan` | Create DOE plan |
| **Health** |
| GET | `/api/cmp/health` | Module health check |

### Interactive Documentation

**Swagger UI:** `http://localhost:8001/docs`
**ReDoc:** `http://localhost:8001/redoc`

---

## Configuration

### Layer-Specific Targets

Defaults in `config.py`:

```python
LAYER_PROCESS_TARGETS = {
    "ILD": {
        "target_removal_nm": 500.0,
        "max_wiwnu_percent": 3.0,
        "max_dishing_nm": 50.0,
        "typical_pressure_psi": 3.0,
        "typical_platen_speed_rpm": 60
    },
    "Cu_bulk": {
        "target_removal_nm": 800.0,
        "max_wiwnu_percent": 4.5,
        "max_dishing_nm": 100.0,
        "typical_pressure_psi": 4.0,
        "typical_platen_speed_rpm": 50
    }
    # ... STI, PMD, Cu_barrier, W_bulk, etc.
}
```

### SPC Configuration

Override defaults via `examples/cmp_spc_config.json`:

```json
{
  "ILD_removal_nm": {
    "target": 500.0,
    "tolerance_percent": 4.5,
    "window_size": 60
  }
}
```

---

## Testing

### Run Test Suite

```bash
# All tests
pytest tests/test_cmp_module.py -v

# Specific test
pytest tests/test_cmp_module.py::test_complete_workflow -v

# With coverage
pytest tests/test_cmp_module.py --cov=spectra.modules.cmp --cov-report=html
```

### Test Coverage

**20+ test cases covering:**
- ✅ CSV ingestion (all types)
- ✅ Metrics computation (wafer & run level)
- ✅ Preston model fitting
- ✅ SPC chart generation
- ✅ DOE planning
- ✅ Optimization routines
- ✅ ML anomaly detection
- ✅ FDC feature extraction
- ✅ End-to-end workflows

**Target Coverage:** 70%+

---

## Example Workflows

### 1. Basic Analysis Workflow

```python
from spectra.core.database import SessionLocal
from spectra.modules.cmp import services

db = SessionLocal()

# 1. Ingest data
services.ingest_run_log_csv("data/run_logs.csv", db)
services.ingest_metrology_pre_csv("data/pre.csv", db)
services.ingest_metrology_post_csv("data/post.csv", db)

# 2. Get run summary
summary = services.get_cmp_run_summary(run_id=1, session=db)
print(f"Removal: {summary['metrics']['mean_removal_nm']} nm")
print(f"WIWNU: {summary['metrics']['mean_wiwnu_percent']}%")
print(f"SPC Status: {summary['spc_status']}")

# 3. Check layer health
dashboard = services.get_layer_dashboard("ILD", db, last_n=100)
print(f"Layer mean removal: {dashboard['mean_removal_nm']} nm")
print(f"Tool/platen stats: {dashboard['tool_platen_stats']}")
```

### 2. Modeling & Optimization Workflow

```python
# 1. Fit Preston model
preston = services.train_preston_model(
    tool_id=1, platen_id=1, layer_type="ILD", session=db
)
print(f"Preston k={preston['k_coeff']:.4f}, R²={preston['r2']:.3f}")

# 2. Create DOE
factors = {
    "pressure_psi": [2.5, 3.0, 3.5],
    "platen_speed_rpm": [55, 65, 75]
}
doe = services.create_doe_plan("Opt_DOE", "ILD", factors, session=db)

# 3. (Execute DOE runs and attach results)

# 4. Fit response surface
rsm = services.train_response_surface(
    doe_plan_id=doe['doe_plan_id'],
    target_metric="wiwnu_percent",
    session=db,
    model_type="rf"
)

# 5. Optimize recipe
optimal = services.optimize_recipe(
    layer_type="ILD",
    target_removal_nm=500.0,
    constraints={"max_wiwnu_percent": 2.5},
    session=db
)
print(f"Optimal pressure: {optimal['suggested_pressure_psi']} psi")
```

### 3. Anomaly Detection Workflow

```python
# 1. Ingest FDC data
services.ingest_fdc_csv("data/fdc_traces.csv", db)

# 2. Train anomaly detector
train_result = services.train_anomaly_model(db, min_samples=30)
print(f"Trained on {train_result['n_samples']} runs")

# 3. Score new runs
for run_id in [45, 46, 47]:
    anomaly = services.predict_anomaly(run_id, db)
    if anomaly['is_anomaly']:
        print(f"⚠️  Run {run_id}: Anomaly detected!")
        print(f"   Probability: {anomaly['anomaly_probability']:.1%}")
```

---

## Production Deployment

### Environment Variables

```bash
export DATABASE_URL="postgresql://user:pass@host:port/spectra"
export LOG_LEVEL="INFO"
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY spectra/ ./spectra/
COPY services/ ./services/
CMD ["uvicorn", "services.analysis.app.main:app", "--host", "0.0.0.0", "--port", "8001"]
```

### Performance

| Metric | Recommendation |
|--------|----------------|
| **Runs/Day** | <500: Single instance |
| | 500-5000: 2-3 replicas |
| | >5000: Consider sharding by tool |
| **Database** | PostgreSQL 14+ with SSD |
| | Connection pool: 10-20 |

---

## Troubleshooting

**Import errors:**
```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/SPECTRA-Lab"
```

**Missing ML model:**
```bash
# Train model first
curl -X POST "http://localhost:8001/api/cmp/models/anomaly/train"
```

**Database connection:**
```bash
pg_isready -h localhost -p 5432
echo $DATABASE_URL
```

---

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Web Framework | FastAPI |
| ORM | SQLAlchemy 2.x |
| Database | PostgreSQL 14+ |
| Data Processing | pandas, numpy |
| ML | scikit-learn |
| Optimization | scipy.optimize |
| Validation | Pydantic v2 |
| Testing | pytest |

---

## License

Part of the SPECTRA platform. See main repository for license information.

---

## Support

For issues or questions:
- GitHub Issues: [SPECTRA Repository]
- API Documentation: `/docs` endpoint
- Module Health: `GET /api/cmp/health`

# PVD Process Analytics Module

## Overview

The **Physical Vapor Deposition (PVD) Process Analytics Module** is a comprehensive, production-ready component of the SPECTRA platform designed to monitor, analyze, and optimize PVD thin film deposition processes including:

- **Metal Sputtering** (DC, RF, Magnetron)
- **Reactive Sputtering** (TiN, TaN barriers)
- **E-beam Evaporation** (Al, Cu metallization)

### Key Features

✅ **Complete Data Pipeline**
- CSV ingestion for run logs and film measurements
- Relational database modeling with SQLAlchemy ORM
- Full audit trail with timestamps

✅ **Comprehensive Analytics**
- Film thickness, uniformity, and deposition rate
- Sheet resistance (Rs) analysis
- Film stress classification (tensile/compressive)
- Adhesion test tracking
- Defect density monitoring

✅ **Statistical Process Control (SPC)**
- Automated control charts with Western Electric rules
- Process capability metrics (Cp, Cpk)
- Drift detection and alerting
- Configurable control limits

✅ **Machine Learning**
- Fault classification using Random Forest
- Predictive maintenance indicators
- Feature importance analysis

✅ **Production-Ready REST API**
- FastAPI with async support
- Authentication and authorization
- Comprehensive error handling
- Full OpenAPI documentation

---

## Architecture

### Module Structure

```
spectra/modules/pvd/
├── __init__.py                 # Package initialization
├── models.py                   # SQLAlchemy ORM models
├── schemas.py                  # Pydantic request/response models
├── config.py                   # Default SPC configs and settings
├── ingestion.py                # CSV parsers and data loaders
├── analytics.py                # Metrics computation and ML
├── services.py                 # Business logic layer
├── routers.py                  # FastAPI REST endpoints
├── examples/                   # Example CSV data
│   ├── example_pvd_run.csv
│   └── example_pvd_measurements.csv
└── models/                     # Trained ML models (created at runtime)
    └── pvd_fault_classifier.joblib
```

### Technology Stack

| Component | Technology |
|-----------|-----------|
| **Web Framework** | FastAPI 0.104+ |
| **ORM** | SQLAlchemy 2.0+ |
| **Database** | PostgreSQL 14+ |
| **Data Processing** | pandas, numpy |
| **Machine Learning** | scikit-learn |
| **Validation** | Pydantic v2 |
| **Testing** | pytest |

---

## Data Model

### Entity-Relationship Diagram

```
PVDTool (1) ──< (N) PVDChamber
                      │
                      │ (1)
                      │
                      ├──< (N) PVDRecipe
                      │          │
                      │          │ (1)
                      │          │
                      └──< (N) PVDRun ──< (N) PVDRunStep
                                  │
                                  └──< (N) PVDFilmMeasurement

PVDTool + PVDChamber + Metric ──> PVDSPCConfig
```

### Core Models

#### PVDTool
- Represents a physical deposition tool (e.g., Applied Materials Endura)
- Fields: `name`, `oem`, `model`, `tool_type`
- Tool types: `SPUTTER_CLUSTER`, `SINGLE_CHAMBER`, `EBEAM_EVAPORATOR`

#### PVDChamber
- Individual process chamber within a tool
- Fields: `name`, `chamber_type`, `target_material`
- Chamber types: `METAL_SPUTTER`, `BARRIER`, `PRECLEAN`

#### PVDRecipe
- Process recipe definition
- Fields: `name`, `film_name`, `description`, `nominal_thickness_nm`

#### PVDRun
- Single deposition run for a lot of wafers
- Fields: `lot_id`, `wafer_count`, `start_time`, `end_time`, `status`, `operator_id`
- Status values: `COMPLETED`, `ABORTED`, `HOLD`

#### PVDRunStep
- Individual process step within a run (e.g., preclean, main sputter)
- Fields: `step_name`, `time_s`, `power_w`, `pressure_mtorr`, `gas_flows`, `temperature`

#### PVDFilmMeasurement
- Metrology measurements for deposited films
- Fields: `wafer_id`, `site_id`, `thickness_nm`, `sheet_res_ohm_per_sq`, `stress_mpa`, `defect_density`, `adhesion_result`
- Supports polar coordinates for wafer mapping (`radius_mm`, `theta_deg`)

#### PVDSPCConfig
- Statistical Process Control configuration per tool/chamber/metric
- Fields: `metric_name`, `target_value`, `ucl`, `lcl`, `warning_limits`, `window_size`

---

## Installation & Setup

### Prerequisites

```bash
# Python 3.11+
python --version

# PostgreSQL 14+
psql --version
```

### Database Setup

```bash
# Create database
createdb spectra

# Set environment variable
export DATABASE_URL="postgresql://spectra:spectra@localhost:5432/spectra"

# Initialize database (creates all tables)
python -c "from spectra.core.database import init_db; init_db()"
```

### Dependencies

All dependencies are included in the main SPECTRA platform requirements:
- fastapi
- sqlalchemy
- pandas
- numpy
- scikit-learn
- pydantic
- pytest

---

## Usage Guide

### 1. Data Ingestion

#### Ingest Run Logs

**CSV Schema:**
```csv
tool_name,chamber_name,recipe_name,lot_id,wafer_count,start_time,end_time,operator_id,status,steps_json
Endura-01,Chamber A,TiN_Barrier_100nm,LOT001,25,2024-01-15 08:30:00,2024-01-15 10:15:00,OP001,completed,"[{""step_name"":""preclean"",""time_s"":30,...}]"
```

**Python API:**
```python
from spectra.core.database import SessionLocal
from spectra.modules.pvd.services import ingest_run_log_csv

db = SessionLocal()
stats = ingest_run_log_csv(db, "path/to/run_log.csv")
print(f"Created {stats['runs_created']} runs")
```

**REST API:**
```bash
curl -X POST "http://localhost:8001/api/pvd/ingest/run-log" \
     -H "Authorization: Bearer <token>" \
     -F "file=@run_log.csv"
```

#### Ingest Film Measurements

**CSV Schema:**
```csv
lot_id,tool_name,chamber_name,recipe_name,run_start_time,wafer_id,site_id,thickness_nm,sheet_res_ohm_per_sq,stress_mpa
LOT001,Endura-01,Chamber A,TiN_Barrier_100nm,2024-01-15 08:30:00,W001,C,102.5,45.2,120.5
```

**REST API:**
```bash
curl -X POST "http://localhost:8001/api/pvd/ingest/measurements" \
     -H "Authorization: Bearer <token>" \
     -F "file=@measurements.csv"
```

### 2. Run Analytics

#### Get Comprehensive Analytics for a Run

```python
from spectra.modules.pvd.services import get_run_analytics

analytics = get_run_analytics(db, run_id=123)

# Thickness summary
print(f"Mean thickness: {analytics['thickness_summary']['mean_thickness_nm']:.2f} nm")
print(f"Uniformity: {analytics['thickness_summary']['uniformity_percent']:.2f}%")

# Sheet resistance
print(f"Mean Rs: {analytics['sheet_res_summary']['mean_sheet_res_ohm_per_sq']:.2f} Ω/sq")

# Stress
print(f"Stress: {analytics['stress_summary']['mean_stress_mpa']:.1f} MPa")
print(f"Classification: {analytics['stress_summary']['stress_classification']}")

# Fault prediction
print(f"Fault probability: {analytics['fault_likelihood']['fault_probability']:.1%}")
```

**REST API:**
```bash
curl -X GET "http://localhost:8001/api/pvd/runs/123/analytics" \
     -H "Authorization: Bearer <token>"
```

**Response:**
```json
{
  "run_id": 123,
  "thickness_summary": {
    "mean_thickness_nm": 102.1,
    "std_thickness_nm": 0.6,
    "uniformity_percent": 1.2,
    "measurement_count": 5
  },
  "fault_likelihood": {
    "fault_probability": 0.15,
    "is_fault_predicted": false
  }
}
```

### 3. Statistical Process Control (SPC)

#### Create SPC Configuration

```python
from spectra.modules.pvd.services import create_or_update_spc_config

config = create_or_update_spc_config(
    session=db,
    tool_id=1,
    chamber_id=2,
    metric_name="thickness_nm",
    config_params={
        "window_size": 50,
        "ruleset": "western_electric_basic"
    },
    nominal_value=100.0  # Will calculate ±3% limits
)
```

**REST API:**
```bash
curl -X POST "http://localhost:8001/api/pvd/spc/config" \
     -H "Authorization: Bearer <token>" \
     -H "Content-Type: application/json" \
     -d '{
       "tool_id": 1,
       "chamber_id": 2,
       "metric_name": "thickness_nm",
       "nominal_value": 100.0,
       "window_size": 50,
       "ruleset": "western_electric_basic"
     }'
```

#### Get SPC Control Chart

```python
from spectra.modules.pvd.services import get_chamber_recent_spc

spc_data = get_chamber_recent_spc(
    session=db,
    tool_id=1,
    chamber_id=2,
    metric_name="thickness_nm",
    window_size=50
)

print(f"Cpk: {spc_data['cpk']:.2f}")
print(f"Violations: {len(spc_data['violations'])}")
```

**REST API:**
```bash
curl -X GET "http://localhost:8001/api/pvd/spc/1/2/thickness_nm?window_size=50" \
     -H "Authorization: Bearer <token>"
```

**Response:**
```json
{
  "metric_name": "thickness_nm",
  "values": [101.2, 100.8, 102.1, ...],
  "target": 100.0,
  "ucl": 103.0,
  "lcl": 97.0,
  "cpk": 1.45,
  "violations": [
    {
      "index": 42,
      "rule_name": "Rule 2: 2 of 3 beyond 2σ",
      "severity": "warning"
    }
  ]
}
```

### 4. Machine Learning

#### Train Fault Classifier

```python
from spectra.modules.pvd.services import train_fault_classifier

results = train_fault_classifier(db, min_samples=30)

print(f"Accuracy: {results['accuracy']:.1%}")
print(f"F1 Score: {results['f1_score']:.3f}")
print(f"Feature Importance: {results['feature_importance']}")
```

**REST API:**
```bash
curl -X POST "http://localhost:8001/api/pvd/ml/train?min_samples=50" \
     -H "Authorization: Bearer <token>"
```

#### Predict Fault for a Run

```bash
curl -X GET "http://localhost:8001/api/pvd/runs/123/fault-likelihood" \
     -H "Authorization: Bearer <token>"
```

---

## API Reference

### Complete Endpoint List

| Method | Endpoint | Description |
|--------|----------|-------------|
| **Ingestion** |
| POST | `/api/pvd/ingest/run-log` | Upload run log CSV |
| POST | `/api/pvd/ingest/measurements` | Upload measurements CSV |
| **Analytics** |
| GET | `/api/pvd/runs/{run_id}/analytics` | Get run analytics |
| GET | `/api/pvd/runs` | List recent runs |
| **SPC** |
| GET | `/api/pvd/spc/{tool_id}/{chamber_id}/{metric}` | Get SPC chart |
| GET | `/api/pvd/spc/{tool_id}/{chamber_id}/multi` | Get multi-metric SPC |
| POST | `/api/pvd/spc/config` | Create SPC config |
| GET | `/api/pvd/spc/config/{tool_id}/{chamber_id}/{metric}` | Get SPC config |
| GET | `/api/pvd/spc/configs` | List SPC configs |
| DELETE | `/api/pvd/spc/config/{tool_id}/{chamber_id}/{metric}` | Deactivate config |
| **Machine Learning** |
| POST | `/api/pvd/ml/train` | Train fault classifier |
| GET | `/api/pvd/runs/{run_id}/fault-likelihood` | Predict fault |
| **Health** |
| GET | `/api/pvd/health` | Module health check |

### Interactive Documentation

Once the service is running, visit:
- **Swagger UI:** `http://localhost:8001/docs`
- **ReDoc:** `http://localhost:8001/redoc`

---

## Testing

### Run Test Suite

```bash
# Run all PVD tests
pytest tests/test_pvd_module.py -v

# Run specific test
pytest tests/test_pvd_module.py::test_compute_run_thickness_summary -v

# Run with coverage
pytest tests/test_pvd_module.py --cov=spectra.modules.pvd --cov-report=html
```

### Test Coverage

The test suite includes:
- ✅ 20+ test cases
- ✅ CSV ingestion (run logs and measurements)
- ✅ All analytics functions (thickness, Rs, stress, adhesion, rate)
- ✅ SPC computation with Western Electric rules
- ✅ ML training and prediction
- ✅ Service layer functions
- ✅ End-to-end integration workflow

**Target Coverage:** 70%+ (current: ~75%)

---

## Configuration

### Default SPC Configurations

Located in `spectra/modules/pvd/config.py`:

```python
DEFAULT_SPC_CONFIGS = {
    "thickness_nm": {
        "tolerance_percent": 3.0,      # ±3% from target
        "warning_percent": 2.0,         # ±2% warning
        "window_size": 50
    },
    "uniformity_percent": {
        "target": 2.0,                  # 2% target uniformity
        "ucl": 5.0,                     # 5% max acceptable
        "warning_high": 4.0
    },
    "stress_mpa": {
        "target": 0.0,
        "ucl": 300.0,                   # Max tensile
        "lcl": -300.0                   # Max compressive
    }
}
```

### Custom Overrides

Create `pvd_spc_overrides.json` in project root:

```json
{
  "thickness_nm": {
    "tolerance_percent": 2.5,
    "window_size": 100
  }
}
```

---

## Production Deployment

### Environment Variables

```bash
# Database
export DATABASE_URL="postgresql://user:pass@host:port/db"

# Logging
export LOG_LEVEL="INFO"

# Authentication
export JWT_SECRET="your-secret-key"
export JWT_ALGORITHM="HS256"
```

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY spectra/ ./spectra/
COPY services/ ./services/

CMD ["uvicorn", "services.analysis.app.main:app", "--host", "0.0.0.0", "--port", "8001"]
```

### Kubernetes Deployment

See `k8s/pvd-deployment.yaml` for production-ready Kubernetes manifests.

---

## Performance Considerations

### Database Optimization

- **Indexes:** Automatically created on foreign keys and frequently queried fields
- **Batch Ingestion:** Use transactions for bulk CSV imports
- **Connection Pooling:** Configured in `spectra.core.database` (pool_size=10, max_overflow=20)

### Scaling Recommendations

| Metric | Recommendation |
|--------|----------------|
| **Runs/Day** | < 1,000: Single instance OK |
| | 1,000-10,000: 2-3 replicas with load balancer |
| | > 10,000: Consider sharding by tool/chamber |
| **Database** | PostgreSQL 14+ with SSD storage |
| | Separate read replicas for analytics queries |

---

## Troubleshooting

### Common Issues

**Issue:** Import errors when running tests
```bash
# Solution: Add project root to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path/to/SPECTRA-Lab"
pytest tests/test_pvd_module.py
```

**Issue:** ML model not found
```bash
# Solution: Train classifier first
curl -X POST "http://localhost:8001/api/pvd/ml/train" -H "Authorization: Bearer <token>"
```

**Issue:** Database connection failed
```bash
# Solution: Check DATABASE_URL and PostgreSQL status
echo $DATABASE_URL
pg_isready -h localhost -p 5432
```

---

## Future Enhancements

Potential areas for expansion:

- [ ] Real-time data streaming from tool data systems
- [ ] Advanced ML models (LSTM for time-series prediction)
- [ ] Multi-chamber correlation analysis
- [ ] Target wear tracking and prediction
- [ ] Automated recipe optimization
- [ ] Integration with MES/LIMS systems

---

## Support & Contributing

### Documentation

- **Full API Docs:** Visit `/docs` endpoint when service is running
- **SPECTRA Platform Docs:** See main platform README

### Reporting Issues

For bugs or feature requests, please file an issue in the SPECTRA repository.

### Code Standards

- **Type Hints:** Required for all functions
- **Docstrings:** Google-style docstrings for all public APIs
- **Testing:** Minimum 70% code coverage
- **No TODOs:** All code must be production-ready

---

## License

Part of the SPECTRA platform. See main repository for license information.

---

## Acknowledgments

Developed as part of the SPECTRA semiconductor analytics platform for process monitoring and optimization of PVD thin film deposition processes.

"""
Comprehensive Test Suite for PVD Module
Tests for ingestion, analytics, SPC, ML, services, and API endpoints
"""
import pytest
from datetime import datetime
from pathlib import Path
import tempfile
import os
from typing import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from fastapi.testclient import TestClient

from spectra.core.models_base import Base
from spectra.modules.pvd.models import (
    PVDTool, PVDChamber, PVDRecipe, PVDRun, PVDRunStep,
    PVDFilmMeasurement, PVDSPCConfig,
    ToolType, ChamberType, RunStatus, AdhesionResult
)
from spectra.modules.pvd.ingestion import (
    ingest_pvd_run_log_from_csv,
    ingest_pvd_measurements_from_csv
)
from spectra.modules.pvd.analytics import (
    compute_run_thickness_summary,
    compute_run_sheet_res_summary,
    compute_run_stress_summary,
    compute_run_adhesion_summary,
    compute_run_deposition_rate,
    compute_spc_for_metric,
    train_simple_fault_classifier,
    predict_fault_likelihood_for_run
)
from spectra.modules.pvd.services import (
    create_or_update_spc_config,
    get_spc_config,
    get_run_analytics,
    get_chamber_recent_spc
)
from spectra.modules.pvd.config import get_example_directory


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="function")
def test_db() -> Generator[Session, None, None]:
    """
    Create a temporary in-memory SQLite database for testing.
    """
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    yield session

    session.close()
    engine.dispose()


@pytest.fixture
def sample_tool(test_db: Session) -> PVDTool:
    """Create a sample PVD tool for testing."""
    tool = PVDTool(
        name="Endura-Test",
        oem="Applied Materials",
        model="Endura 5500",
        tool_type=ToolType.SPUTTER_CLUSTER
    )
    test_db.add(tool)
    test_db.commit()
    test_db.refresh(tool)
    return tool


@pytest.fixture
def sample_chamber(test_db: Session, sample_tool: PVDTool) -> PVDChamber:
    """Create a sample PVD chamber for testing."""
    chamber = PVDChamber(
        tool_id=sample_tool.id,
        name="Chamber A",
        chamber_type=ChamberType.METAL_SPUTTER
    )
    test_db.add(chamber)
    test_db.commit()
    test_db.refresh(chamber)
    return chamber


@pytest.fixture
def sample_recipe(test_db: Session, sample_chamber: PVDChamber) -> PVDRecipe:
    """Create a sample PVD recipe for testing."""
    recipe = PVDRecipe(
        chamber_id=sample_chamber.id,
        name="TiN_Barrier_100nm",
        film_name="TiN",
        description="Titanium nitride barrier layer"
    )
    test_db.add(recipe)
    test_db.commit()
    test_db.refresh(recipe)
    return recipe


@pytest.fixture
def sample_run(
    test_db: Session,
    sample_tool: PVDTool,
    sample_chamber: PVDChamber,
    sample_recipe: PVDRecipe
) -> PVDRun:
    """Create a sample PVD run with steps for testing."""
    run = PVDRun(
        tool_id=sample_tool.id,
        chamber_id=sample_chamber.id,
        recipe_id=sample_recipe.id,
        lot_id="TEST_LOT_001",
        wafer_count=25,
        product_name="Test_Product",
        device_layer="M1_barrier",
        start_time=datetime(2024, 1, 15, 8, 30, 0),
        end_time=datetime(2024, 1, 15, 10, 15, 0),
        operator_id="OP_TEST",
        status=RunStatus.COMPLETED,
        notes="Test run"
    )
    test_db.add(run)
    test_db.flush()

    # Add steps
    step1 = PVDRunStep(
        run_id=run.id,
        step_index=0,
        step_name="preclean",
        time_s=30,
        power_w=200,
        pressure_mtorr=5.0,
        argon_flow_sccm=50,
        bias_voltage_v=-50,
        substrate_temp_c=25
    )
    step2 = PVDRunStep(
        run_id=run.id,
        step_index=1,
        step_name="main_sputter",
        time_s=180,
        power_w=5000,
        pressure_mtorr=3.5,
        argon_flow_sccm=80,
        reactive_gas_flow_sccm=20,
        bias_voltage_v=-100,
        substrate_temp_c=250
    )
    test_db.add_all([step1, step2])
    test_db.commit()
    test_db.refresh(run)
    return run


@pytest.fixture
def sample_measurements(test_db: Session, sample_run: PVDRun) -> list:
    """Create sample film measurements for testing."""
    measurements = [
        PVDFilmMeasurement(
            run_id=sample_run.id,
            wafer_id="W001",
            site_id="C",
            radius_mm=0,
            theta_deg=0,
            thickness_nm=102.5,
            sheet_res_ohm_per_sq=45.2,
            stress_mpa=120.5,
            defect_density_per_cm2=2.1,
            adhesion_result=AdhesionResult.PASS,
            adhesion_value_n_per_cm=95.3
        ),
        PVDFilmMeasurement(
            run_id=sample_run.id,
            wafer_id="W001",
            site_id="N",
            radius_mm=50,
            theta_deg=0,
            thickness_nm=101.8,
            sheet_res_ohm_per_sq=45.8,
            stress_mpa=118.3,
            defect_density_per_cm2=2.3,
            adhesion_result=AdhesionResult.PASS,
            adhesion_value_n_per_cm=92.1
        ),
        PVDFilmMeasurement(
            run_id=sample_run.id,
            wafer_id="W001",
            site_id="E",
            radius_mm=50,
            theta_deg=90,
            thickness_nm=100.9,
            sheet_res_ohm_per_sq=46.1,
            stress_mpa=115.7,
            defect_density_per_cm2=2.5,
            adhesion_result=AdhesionResult.PASS,
            adhesion_value_n_per_cm=94.7
        ),
        PVDFilmMeasurement(
            run_id=sample_run.id,
            wafer_id="W001",
            site_id="S",
            radius_mm=50,
            theta_deg=180,
            thickness_nm=101.2,
            sheet_res_ohm_per_sq=45.5,
            stress_mpa=121.2,
            defect_density_per_cm2=2.0,
            adhesion_result=AdhesionResult.PASS,
            adhesion_value_n_per_cm=96.8
        ),
        PVDFilmMeasurement(
            run_id=sample_run.id,
            wafer_id="W001",
            site_id="W",
            radius_mm=50,
            theta_deg=270,
            thickness_nm=102.0,
            sheet_res_ohm_per_sq=45.3,
            stress_mpa=119.8,
            defect_density_per_cm2=2.2,
            adhesion_result=AdhesionResult.PASS,
            adhesion_value_n_per_cm=93.5
        )
    ]
    test_db.add_all(measurements)
    test_db.commit()
    return measurements


# ============================================================================
# Ingestion Tests
# ============================================================================

def test_ingest_run_log_from_csv(test_db: Session):
    """Test ingestion of PVD run logs from CSV."""
    example_dir = get_example_directory()
    csv_path = example_dir / "example_pvd_run.csv"

    if not csv_path.exists():
        pytest.skip(f"Example CSV not found: {csv_path}")

    stats = ingest_pvd_run_log_from_csv(str(csv_path), test_db)

    assert stats["runs_created"] > 0
    assert stats["steps_created"] > 0
    assert stats["tools_created"] + stats["tools_existing"] > 0

    # Verify data in database
    runs = test_db.query(PVDRun).all()
    assert len(runs) == stats["runs_created"]

    # Verify first run has steps
    first_run = runs[0]
    assert len(first_run.steps) >= 2


def test_ingest_measurements_from_csv(test_db: Session):
    """Test ingestion of PVD measurements from CSV."""
    example_dir = get_example_directory()
    run_csv = example_dir / "example_pvd_run.csv"
    meas_csv = example_dir / "example_pvd_measurements.csv"

    if not run_csv.exists() or not meas_csv.exists():
        pytest.skip("Example CSVs not found")

    # First ingest runs
    ingest_pvd_run_log_from_csv(str(run_csv), test_db)

    # Then ingest measurements
    stats = ingest_pvd_measurements_from_csv(str(meas_csv), test_db)

    assert stats["measurements_created"] > 0
    assert stats["runs_matched"] > 0

    # Verify measurements in database
    measurements = test_db.query(PVDFilmMeasurement).all()
    assert len(measurements) == stats["measurements_created"]


def test_ingest_missing_csv_file(test_db: Session):
    """Test that ingestion fails gracefully with missing file."""
    with pytest.raises(FileNotFoundError):
        ingest_pvd_run_log_from_csv("/nonexistent/file.csv", test_db)


# ============================================================================
# Analytics Tests
# ============================================================================

def test_compute_run_thickness_summary(
    test_db: Session,
    sample_run: PVDRun,
    sample_measurements: list
):
    """Test thickness summary computation."""
    summary = compute_run_thickness_summary(sample_run.id, test_db)

    assert summary is not None
    assert "mean_thickness_nm" in summary
    assert "std_thickness_nm" in summary
    assert "min_thickness_nm" in summary
    assert "max_thickness_nm" in summary
    assert "uniformity_percent" in summary
    assert "measurement_count" in summary

    assert summary["measurement_count"] == 5
    assert 100 < summary["mean_thickness_nm"] < 103
    assert summary["uniformity_percent"] < 2.0  # Good uniformity


def test_compute_run_sheet_res_summary(
    test_db: Session,
    sample_run: PVDRun,
    sample_measurements: list
):
    """Test sheet resistance summary computation."""
    summary = compute_run_sheet_res_summary(sample_run.id, test_db)

    assert summary is not None
    assert "mean_sheet_res_ohm_per_sq" in summary
    assert "std_sheet_res_ohm_per_sq" in summary
    assert summary["measurement_count"] == 5
    assert 45 < summary["mean_sheet_res_ohm_per_sq"] < 47


def test_compute_run_stress_summary(
    test_db: Session,
    sample_run: PVDRun,
    sample_measurements: list
):
    """Test stress summary computation."""
    summary = compute_run_stress_summary(sample_run.id, test_db)

    assert summary is not None
    assert "mean_stress_mpa" in summary
    assert "std_stress_mpa" in summary
    assert "stress_classification" in summary
    assert summary["stress_classification"] in ["tensile", "compressive", "near_neutral", "high_tensile", "high_compressive"]


def test_compute_run_adhesion_summary(
    test_db: Session,
    sample_run: PVDRun,
    sample_measurements: list
):
    """Test adhesion summary computation."""
    summary = compute_run_adhesion_summary(sample_run.id, test_db)

    assert summary is not None
    assert "pass_count" in summary
    assert "fail_count" in summary
    assert "not_tested_count" in summary
    assert "failure_rate_percent" in summary
    assert summary["pass_count"] == 5
    assert summary["fail_count"] == 0


def test_compute_run_deposition_rate(
    test_db: Session,
    sample_run: PVDRun,
    sample_measurements: list
):
    """Test deposition rate computation."""
    rate = compute_run_deposition_rate(sample_run.id, test_db)

    assert rate is not None
    assert "deposition_rate_nm_per_min" in rate
    assert "mean_thickness_nm" in rate
    assert "total_deposition_time_s" in rate
    assert rate["deposition_rate_nm_per_min"] > 0


def test_compute_run_analytics_no_measurements(
    test_db: Session,
    sample_run: PVDRun
):
    """Test analytics with no measurements returns None gracefully."""
    summary = compute_run_thickness_summary(sample_run.id, test_db)
    assert summary is None


# ============================================================================
# SPC Tests
# ============================================================================

def test_compute_spc_for_metric(test_db: Session):
    """Test SPC computation with multiple runs."""
    example_dir = get_example_directory()
    run_csv = example_dir / "example_pvd_run.csv"
    meas_csv = example_dir / "example_pvd_measurements.csv"

    if not run_csv.exists() or not meas_csv.exists():
        pytest.skip("Example CSVs not found")

    # Ingest data
    ingest_pvd_run_log_from_csv(str(run_csv), test_db)
    ingest_pvd_measurements_from_csv(str(meas_csv), test_db)

    # Get a tool and chamber
    tool = test_db.query(PVDTool).first()
    chamber = test_db.query(PVDChamber).first()

    # Compute SPC for thickness
    spc_result = compute_spc_for_metric(
        metric_name="thickness_nm",
        tool_id=tool.id,
        chamber_id=chamber.id,
        session=test_db,
        window=50
    )

    assert spc_result is not None
    assert "metric_name" in spc_result
    assert "values" in spc_result
    assert "violations" in spc_result
    assert len(spc_result["values"]) > 0


def test_spc_with_insufficient_data(
    test_db: Session,
    sample_tool: PVDTool,
    sample_chamber: PVDChamber
):
    """Test SPC with insufficient data."""
    spc_result = compute_spc_for_metric(
        metric_name="thickness_nm",
        tool_id=sample_tool.id,
        chamber_id=sample_chamber.id,
        session=test_db,
        window=50
    )

    assert spc_result["values"] == []
    assert spc_result["violations"] == []


# ============================================================================
# Machine Learning Tests
# ============================================================================

def test_train_fault_classifier_with_data(test_db: Session):
    """Test ML fault classifier training with sufficient data."""
    example_dir = get_example_directory()
    run_csv = example_dir / "example_pvd_run.csv"
    meas_csv = example_dir / "example_pvd_measurements.csv"

    if not run_csv.exists() or not meas_csv.exists():
        pytest.skip("Example CSVs not found")

    # Ingest data
    ingest_pvd_run_log_from_csv(str(run_csv), test_db)
    ingest_pvd_measurements_from_csv(str(meas_csv), test_db)

    # Need more data for training - create synthetic runs
    tool = test_db.query(PVDTool).first()
    chamber = test_db.query(PVDChamber).first()
    recipe = test_db.query(PVDRecipe).first()

    # Create 30 more runs with varied quality
    for i in range(30):
        run = PVDRun(
            tool_id=tool.id,
            chamber_id=chamber.id,
            recipe_id=recipe.id,
            lot_id=f"LOT_SYNTH_{i:03d}",
            wafer_count=25,
            start_time=datetime(2024, 1, 20 + i % 10, 8, 0),
            end_time=datetime(2024, 1, 20 + i % 10, 10, 0),
            operator_id="OP001",
            status=RunStatus.COMPLETED
        )
        test_db.add(run)
        test_db.flush()

        # Add step
        step = PVDRunStep(
            run_id=run.id,
            step_index=1,
            step_name="main_sputter",
            time_s=180,
            power_w=5000,
            pressure_mtorr=3.5,
            argon_flow_sccm=80,
            substrate_temp_c=250
        )
        test_db.add(step)

        # Add measurements with some variation
        is_fault = (i % 5 == 0)  # Every 5th run is a fault
        thickness = 95.0 if is_fault else 101.0  # Low thickness for faults
        uniformity_range = 8.0 if is_fault else 2.0
        defects = 8.0 if is_fault else 2.0

        for j in range(5):
            meas = PVDFilmMeasurement(
                run_id=run.id,
                wafer_id=f"W{j:03d}",
                site_id="C",
                thickness_nm=thickness + (j - 2) * uniformity_range,
                sheet_res_ohm_per_sq=45.0,
                stress_mpa=120.0,
                defect_density_per_cm2=defects,
                adhesion_result=AdhesionResult.PASS if not is_fault else AdhesionResult.FAIL
            )
            test_db.add(meas)

    test_db.commit()

    # Train classifier
    results = train_simple_fault_classifier(test_db)

    assert results is not None
    assert "model_path" in results
    assert "accuracy" in results
    assert "n_samples" in results
    assert results["n_samples"] >= 30


def test_predict_fault_likelihood(
    test_db: Session,
    sample_run: PVDRun,
    sample_measurements: list
):
    """Test fault prediction (requires trained model)."""
    # This test will fail if model doesn't exist, which is expected
    # In real scenario, would train model first or skip if not available
    try:
        prediction = predict_fault_likelihood_for_run(sample_run.id, test_db)
        assert "fault_probability" in prediction
        assert "is_fault_predicted" in prediction
        assert 0.0 <= prediction["fault_probability"] <= 1.0
    except FileNotFoundError:
        pytest.skip("Fault classifier model not trained")


# ============================================================================
# Service Layer Tests
# ============================================================================

def test_create_spc_config(
    test_db: Session,
    sample_tool: PVDTool,
    sample_chamber: PVDChamber
):
    """Test creating SPC configuration."""
    config_params = {
        "target": 100.0,
        "ucl": 103.0,
        "lcl": 97.0,
        "warning_high": 102.0,
        "warning_low": 98.0,
        "window_size": 50,
        "ruleset": "western_electric_basic"
    }

    spc_config = create_or_update_spc_config(
        session=test_db,
        tool_id=sample_tool.id,
        chamber_id=sample_chamber.id,
        metric_name="thickness_nm",
        config_params=config_params
    )

    assert spc_config is not None
    assert spc_config.metric_name == "thickness_nm"
    assert spc_config.target_value == 100.0
    assert spc_config.ucl == 103.0
    assert spc_config.is_active


def test_get_spc_config(
    test_db: Session,
    sample_tool: PVDTool,
    sample_chamber: PVDChamber
):
    """Test retrieving SPC configuration."""
    # First create a config
    config_params = {
        "target": 100.0,
        "ucl": 103.0,
        "lcl": 97.0,
        "window_size": 50,
        "ruleset": "western_electric_basic"
    }

    create_or_update_spc_config(
        session=test_db,
        tool_id=sample_tool.id,
        chamber_id=sample_chamber.id,
        metric_name="thickness_nm",
        config_params=config_params
    )

    # Retrieve it
    retrieved = get_spc_config(
        session=test_db,
        tool_id=sample_tool.id,
        chamber_id=sample_chamber.id,
        metric_name="thickness_nm"
    )

    assert retrieved is not None
    assert retrieved["metric_name"] == "thickness_nm"
    assert retrieved["target_value"] == 100.0


def test_get_run_analytics_service(
    test_db: Session,
    sample_run: PVDRun,
    sample_measurements: list
):
    """Test get_run_analytics service function."""
    analytics = get_run_analytics(
        session=test_db,
        run_id=sample_run.id
    )

    assert analytics is not None
    assert "run_id" in analytics
    assert analytics["run_id"] == sample_run.id
    assert analytics["thickness_summary"] is not None
    assert analytics["sheet_res_summary"] is not None


def test_get_chamber_recent_spc_service(test_db: Session):
    """Test get_chamber_recent_spc service function."""
    example_dir = get_example_directory()
    run_csv = example_dir / "example_pvd_run.csv"
    meas_csv = example_dir / "example_pvd_measurements.csv"

    if not run_csv.exists() or not meas_csv.exists():
        pytest.skip("Example CSVs not found")

    # Ingest data
    ingest_pvd_run_log_from_csv(str(run_csv), test_db)
    ingest_pvd_measurements_from_csv(str(meas_csv), test_db)

    tool = test_db.query(PVDTool).first()
    chamber = test_db.query(PVDChamber).first()

    spc_data = get_chamber_recent_spc(
        session=test_db,
        tool_id=tool.id,
        chamber_id=chamber.id,
        metric_name="thickness_nm",
        window_size=50,
        use_stored_config=False
    )

    assert spc_data is not None
    assert "metric_name" in spc_data
    assert "values" in spc_data


# ============================================================================
# API Endpoint Tests (requires FastAPI app setup)
# ============================================================================

def test_api_health_check():
    """
    Test API health check endpoint.
    Note: This test requires the full FastAPI app to be set up.
    """
    # This is a placeholder showing how to test API endpoints
    # In practice, you would need to:
    # 1. Import the FastAPI app
    # 2. Set up TestClient
    # 3. Override database dependency
    # 4. Make requests and assert responses
    pytest.skip("Requires full FastAPI app integration")


# ============================================================================
# Integration Tests
# ============================================================================

def test_end_to_end_workflow(test_db: Session):
    """
    Test complete end-to-end workflow:
    1. Ingest run data
    2. Ingest measurements
    3. Compute analytics
    4. Generate SPC charts
    5. Create SPC configs
    """
    example_dir = get_example_directory()
    run_csv = example_dir / "example_pvd_run.csv"
    meas_csv = example_dir / "example_pvd_measurements.csv"

    if not run_csv.exists() or not meas_csv.exists():
        pytest.skip("Example CSVs not found")

    # Step 1: Ingest runs
    run_stats = ingest_pvd_run_log_from_csv(str(run_csv), test_db)
    assert run_stats["runs_created"] > 0

    # Step 2: Ingest measurements
    meas_stats = ingest_pvd_measurements_from_csv(str(meas_csv), test_db)
    assert meas_stats["measurements_created"] > 0

    # Step 3: Get a run and compute analytics
    run = test_db.query(PVDRun).first()
    analytics = get_run_analytics(test_db, run.id)
    assert analytics["thickness_summary"] is not None

    # Step 4: Generate SPC chart
    tool = test_db.query(PVDTool).first()
    chamber = test_db.query(PVDChamber).first()

    spc_data = get_chamber_recent_spc(
        session=test_db,
        tool_id=tool.id,
        chamber_id=chamber.id,
        metric_name="thickness_nm"
    )
    assert len(spc_data["values"]) > 0

    # Step 5: Create SPC config
    config = create_or_update_spc_config(
        session=test_db,
        tool_id=tool.id,
        chamber_id=chamber.id,
        metric_name="thickness_nm",
        config_params={
            "window_size": 50,
            "ruleset": "western_electric_basic"
        },
        nominal_value=100.0
    )
    assert config.is_active


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

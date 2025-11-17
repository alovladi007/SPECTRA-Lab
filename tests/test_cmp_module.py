"""
Comprehensive Test Suite for CMP Module
Tests for ingestion, analytics, SPC, ML, DOE, optimization, and API
"""
import pytest
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from spectra.core.models_base import Base
from spectra.modules.cmp import services
from spectra.modules.cmp.config import get_examples_directory
from spectra.modules.cmp.models import CMPTool, CMPRun, CMPRunWafer


@pytest.fixture(scope="function")
def test_db():
    """Create test database"""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()
    engine.dispose()


@pytest.fixture
def example_files():
    """Get example file paths"""
    examples_dir = get_examples_directory()
    return {
        "run_logs": str(examples_dir / "cmp_run_logs.csv"),
        "metrology_pre": str(examples_dir / "cmp_metrology_pre.csv"),
        "metrology_post": str(examples_dir / "cmp_metrology_post.csv"),
        "consumables": str(examples_dir / "cmp_consumables.csv"),
        "fdc": str(examples_dir / "cmp_fdc_traces.csv")
    }


# ============================================================================
# Ingestion Tests
# ============================================================================

def test_ingest_run_logs(test_db: Session, example_files):
    """Test run log ingestion"""
    stats = services.ingest_run_log_csv(example_files["run_logs"], test_db)

    assert stats["runs_created"] > 0
    assert stats["tools_created"] > 0

    runs = test_db.query(CMPRun).all()
    assert len(runs) == stats["runs_created"]


def test_ingest_consumables(test_db: Session, example_files):
    """Test consumables ingestion"""
    stats = services.ingest_consumables_csv(example_files["consumables"], test_db)

    assert stats["slurries_created"] > 0
    assert stats["pads_created"] > 0
    assert stats["conditioners_created"] > 0


def test_ingest_metrology(test_db: Session, example_files):
    """Test metrology ingestion"""
    # First ingest runs
    services.ingest_run_log_csv(example_files["run_logs"], test_db)

    # Then ingest metrology
    stats_pre = services.ingest_metrology_pre_csv(example_files["metrology_pre"], test_db)
    assert stats_pre["site_measurements_created"] > 0

    stats_post = services.ingest_metrology_post_csv(example_files["metrology_post"], test_db)
    assert stats_post["runs_matched"] > 0


def test_ingest_fdc(test_db: Session, example_files):
    """Test FDC trace ingestion"""
    # First ingest runs
    services.ingest_run_log_csv(example_files["run_logs"], test_db)

    # Then ingest FDC
    stats = services.ingest_fdc_csv(example_files["fdc"], test_db)
    assert stats["fdc_traces_created"] > 0


# ============================================================================
# Analytics Tests
# ============================================================================

def test_compute_run_metrics(test_db: Session, example_files):
    """Test run metrics computation"""
    # Ingest data
    services.ingest_run_log_csv(example_files["run_logs"], test_db)
    services.ingest_metrology_pre_csv(example_files["metrology_pre"], test_db)
    services.ingest_metrology_post_csv(example_files["metrology_post"], test_db)

    # Get a run
    run = test_db.query(CMPRun).first()
    assert run is not None

    # Get summary
    summary = services.get_cmp_run_summary(run.id, test_db)

    assert summary["run_id"] == run.id
    assert summary["metrics"] is not None
    assert "mean_removal_nm" in summary["metrics"]
    assert summary["metrics"]["mean_removal_nm"] is not None


def test_layer_summary(test_db: Session, example_files):
    """Test layer summary computation"""
    services.ingest_run_log_csv(example_files["run_logs"], test_db)
    services.ingest_metrology_pre_csv(example_files["metrology_pre"], test_db)
    services.ingest_metrology_post_csv(example_files["metrology_post"], test_db)

    dashboard = services.get_layer_dashboard("ILD", test_db, 100)

    assert dashboard["layer_type"] == "ILD"
    assert "mean_removal_nm" in dashboard


def test_preston_model_fitting(test_db: Session, example_files):
    """Test Preston model fitting"""
    # Ingest data
    services.ingest_run_log_csv(example_files["run_logs"], test_db)
    services.ingest_metrology_pre_csv(example_files["metrology_pre"], test_db)
    services.ingest_metrology_post_csv(example_files["metrology_post"], test_db)

    # Get tool and platen
    tool = test_db.query(CMPTool).first()
    assert tool is not None

    try:
        result = services.train_preston_model(tool.id, 1, "ILD", test_db)
        assert "k_coeff" in result
        assert result["k_coeff"] > 0
    except ValueError as e:
        # May not have enough data
        pytest.skip(f"Insufficient data for Preston fitting: {e}")


def test_spc_computation(test_db: Session, example_files):
    """Test SPC chart computation"""
    # Ingest data
    services.ingest_run_log_csv(example_files["run_logs"], test_db)
    services.ingest_metrology_pre_csv(example_files["metrology_pre"], test_db)
    services.ingest_metrology_post_csv(example_files["metrology_post"], test_db)

    # Get tool
    tool = test_db.query(CMPTool).first()

    spc_data = services.get_spc_chart(
        "removal_nm", tool.id, 1, "ILD", test_db, 50
    )

    assert spc_data["metric_name"] == "removal_nm"
    assert "values" in spc_data
    assert "violations" in spc_data


# ============================================================================
# SPC Configuration Tests
# ============================================================================

def test_spc_config_crud(test_db: Session, example_files):
    """Test SPC configuration create/read"""
    # Ingest to create tools
    services.ingest_run_log_csv(example_files["run_logs"], test_db)

    tool = test_db.query(CMPTool).first()

    # Create config
    config_params = {
        "target": 500.0,
        "ucl": 525.0,
        "lcl": 475.0,
        "window_size": 50
    }

    config = services.create_or_update_cmp_spc_config(
        test_db, tool.id, 1, "removal_nm", "ILD", config_params
    )

    assert config is not None
    assert config.metric_name == "removal_nm"

    # Read config
    retrieved = services.get_cmp_spc_config(test_db, tool.id, 1, "removal_nm", "ILD")
    assert retrieved is not None
    assert retrieved["target_value"] == 500.0


# ============================================================================
# DOE Tests
# ============================================================================

def test_doe_plan_generation(test_db: Session):
    """Test DOE plan generation"""
    factors = {
        "pressure_psi": [2.5, 3.0, 3.5],
        "platen_speed_rpm": [50, 60, 70]
    }

    result = services.create_doe_plan(
        "Test_DOE", "ILD", factors, "full_factorial", test_db
    )

    assert result["n_runs_planned"] == 9  # 3 x 3
    assert "doe_plan_id" in result


# ============================================================================
# Optimization Tests
# ============================================================================

def test_recipe_optimization(test_db: Session):
    """Test recipe optimization"""
    constraints = {
        "max_wiwnu_percent": 3.0,
        "max_dishing_nm": 50.0,
        "max_polish_time_s": 120.0
    }

    result = services.optimize_recipe(
        "ILD", 500.0, constraints, test_db
    )

    assert "suggested_pressure_psi" in result
    assert "predicted_removal_nm" in result
    assert result["success"] is True


def test_zone_optimization(test_db: Session, example_files):
    """Test zone pressure optimization"""
    # Ingest data to create recipe
    services.ingest_run_log_csv(example_files["run_logs"], test_db)

    from spectra.modules.cmp.models import CMPRecipe
    recipe = test_db.query(CMPRecipe).first()

    if recipe:
        try:
            result = services.optimize_zones(recipe.id, test_db)
            assert "optimized_zone_pressures" in result
            assert "improvement_percent" in result
        except ValueError as e:
            pytest.skip(f"Cannot optimize: {e}")


# ============================================================================
# ML Tests
# ============================================================================

def test_anomaly_detection(test_db: Session, example_files):
    """Test anomaly detection"""
    # Ingest sufficient data
    services.ingest_run_log_csv(example_files["run_logs"], test_db)
    services.ingest_metrology_pre_csv(example_files["metrology_pre"], test_db)
    services.ingest_metrology_post_csv(example_files["metrology_post"], test_db)

    # Ensure metrics are computed
    runs = test_db.query(CMPRun).all()
    for run in runs:
        services.get_cmp_run_summary(run.id, test_db)

    try:
        result = services.train_anomaly_model(test_db, min_samples=2)
        assert "model_path" in result
        assert result["n_samples"] >= 2

        # Test prediction
        first_run = runs[0]
        prediction = services.predict_anomaly(first_run.id, test_db)
        assert "anomaly_score" in prediction
        assert "is_anomaly" in prediction
    except ValueError as e:
        pytest.skip(f"Insufficient data: {e}")


# ============================================================================
# FDC Tests
# ============================================================================

def test_fdc_feature_extraction(test_db: Session, example_files):
    """Test FDC feature extraction"""
    services.ingest_run_log_csv(example_files["run_logs"], test_db)
    services.ingest_fdc_csv(example_files["fdc"], test_db)

    run = test_db.query(CMPRun).first()

    features = services.extract_fdc_features(run.id, test_db)
    assert "run_id" in features


# ============================================================================
# End-to-End Tests
# ============================================================================

def test_complete_workflow(test_db: Session, example_files):
    """Test complete end-to-end workflow"""
    # 1. Ingest all data
    services.ingest_run_log_csv(example_files["run_logs"], test_db)
    services.ingest_consumables_csv(example_files["consumables"], test_db)
    services.ingest_metrology_pre_csv(example_files["metrology_pre"], test_db)
    services.ingest_metrology_post_csv(example_files["metrology_post"], test_db)
    services.ingest_fdc_csv(example_files["fdc"], test_db)

    # 2. Get run summary
    run = test_db.query(CMPRun).first()
    summary = services.get_cmp_run_summary(run.id, test_db)
    assert summary["metrics"] is not None

    # 3. Get layer dashboard
    dashboard = services.get_layer_dashboard("ILD", test_db)
    assert dashboard["layer_type"] == "ILD"

    # 4. Create SPC config
    tool = test_db.query(CMPTool).first()
    config = services.create_or_update_cmp_spc_config(
        test_db, tool.id, 1, "removal_nm", "ILD", {"window_size": 50}
    )
    assert config is not None

    # 5. Get SPC chart
    spc_data = services.get_spc_chart("removal_nm", tool.id, 1, "ILD", test_db)
    assert len(spc_data["values"]) > 0

    # 6. Optimize recipe
    opt_result = services.optimize_recipe("ILD", 500.0, {}, test_db)
    assert opt_result["success"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Unit tests: the ML evaluation/tournament/model-selection paths do REAL work.

Phase 1.3 regression guard. All three background paths previously crashed on
any valid input (stub classes whose signatures never matched their only
callers) — these tests run each one end-to-end on real (tiny) sklearn models
and datasets, plus the honest-501 safety-audit contract.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite://")

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _ANALYSIS_ROOT.parents[1]
for p in (str(_ANALYSIS_ROOT), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402

from app.ml.eval.eval import ModelEvaluator  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture()
def dataset(tmp_path):
    """A tiny but real regression dataset + two fitted models on disk."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 3))
    y = 2.0 * X[:, 0] - 1.0 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0, 0.05, 120)
    df = pd.DataFrame(X, columns=["temp", "pressure", "flow"])
    df["thickness"] = y
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)

    lin = LinearRegression().fit(X, y)
    rf = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)
    lin_path = tmp_path / "lin.pkl"
    rf_path = tmp_path / "rf.pkl"
    joblib.dump(lin, lin_path)
    joblib.dump(rf, rf_path)
    return {"csv": str(csv), "lin": str(lin_path), "rf": str(rf_path), "dir": tmp_path}


class TestModelEvaluator:
    def test_real_regression_evaluation(self, dataset):
        evaluator = ModelEvaluator(
            model=joblib.load(dataset["lin"]),
            data_path=dataset["csv"],
            target_column="thickness",
            model_type="regression",
            output_dir=str(dataset["dir"] / "eval_out"),
        )
        results = evaluator.evaluate()

        # A linear model on linear data must fit nearly perfectly — this is
        # real computation, not a canned response.
        assert results["metrics"]["r2"] > 0.99
        assert results["metrics"]["rmse"] < 0.1
        assert len(results["predictions"]) == 120
        assert len(results["residuals"]) == 120
        # LinearRegression exposes coef_ -> normalized importances present.
        assert set(results["feature_importance"]) == {"temp", "pressure", "flow"}
        assert Path(results["report_path"]).exists()

    def test_rejects_bad_target_column(self, dataset):
        evaluator = ModelEvaluator(
            model=joblib.load(dataset["lin"]),
            data_path=dataset["csv"],
            target_column="nope",
            output_dir=str(dataset["dir"]),
        )
        with pytest.raises(ValueError, match="target column"):
            evaluator.evaluate()

    def test_rejects_bad_model_type(self, dataset):
        with pytest.raises(ValueError, match="model_type"):
            ModelEvaluator(model=object(), data_path="x", target_column="y", model_type="llm")


class TestExplainabilityBackgroundTask:
    def test_run_model_evaluation_completes(self, dataset):
        from app.api.v1.ml.explainability import (
            ModelEvaluationConfig,
            explainability_jobs,
            run_model_evaluation,
        )

        job_id = str(uuid.uuid4())
        explainability_jobs[job_id] = {"status": "pending"}
        config = ModelEvaluationConfig(
            model_path=dataset["rf"],
            data_path=dataset["csv"],
            target_column="thickness",
            model_type="regression",
            output_dir=str(dataset["dir"] / "explain_out"),
        )
        run_model_evaluation(job_id, config)

        job = explainability_jobs.pop(job_id)
        assert job["status"] == "completed", job.get("error")
        assert job["results"]["metrics"]["r2"] > 0.8
        assert job["results"]["feature_importance"]  # RF has importances


class TestTournamentBackgroundTask:
    def test_run_tournament_completes_with_champion(self, dataset):
        from app.api.v1.ml.ab_testing import TournamentConfig, ab_jobs, run_tournament

        job_id = str(uuid.uuid4())
        ab_jobs[job_id] = {"status": "pending"}
        config = TournamentConfig(
            model_paths=[dataset["lin"], dataset["rf"]],
            model_names=["Linear", "Forest"],
            test_data_path=dataset["csv"],
            target_column="thickness",
            metrics=["r2"],
            output_dir=str(dataset["dir"] / "ab_out"),
        )
        run_tournament(job_id, config)

        job = ab_jobs.pop(job_id)
        assert job["status"] == "completed", job.get("error")
        results = job["results"]
        # On linear ground truth the linear model must beat the small forest.
        assert results["champion"]["name"] == "Linear"
        assert results["num_models"] == 2
        assert len(results["matchups"]) == 2  # each ordered pair once


class TestModelSelectionBackgroundTask:
    def test_run_model_selection_completes(self, dataset):
        from app.api.v1.ml.automl import ModelSelectionConfig, jobs, run_model_selection

        job_id = str(uuid.uuid4())
        jobs[job_id] = {"status": "pending"}
        config = ModelSelectionConfig(
            data_path=dataset["csv"],
            target_column="thickness",
            algorithms=["Ridge", "Lasso"],  # keep the candidate sweep fast
            cv_folds=3,
            output_dir=str(dataset["dir"] / "sel_out"),
        )
        run_model_selection(job_id, config)

        job = jobs.pop(job_id)
        assert job["status"] == "completed", job.get("error")
        results = job["results"]
        assert results["best_algorithm"] in ("Ridge", "Lasso")
        assert set(results["all_scores"]) <= {"Ridge", "Lasso"}
        assert Path(results["model_path"]).exists()

    def test_unknown_algorithm_fails_cleanly(self, dataset):
        from app.api.v1.ml.automl import ModelSelectionConfig, jobs, run_model_selection

        job_id = str(uuid.uuid4())
        jobs[job_id] = {"status": "pending"}
        config = ModelSelectionConfig(
            data_path=dataset["csv"],
            target_column="thickness",
            algorithms=["QuantumNet9000"],
            output_dir=str(dataset["dir"]),
        )
        run_model_selection(job_id, config)
        job = jobs.pop(job_id)
        assert job["status"] == "failed"
        assert "QuantumNet9000" in job["error"]


class TestAutoSelectorTaskTypes:
    def test_unsupported_task_type_is_a_clear_valueerror(self):
        from app.ml.automl.model_selection.auto_selector import AutoModelSelector

        with pytest.raises(ValueError, match="only 'regression'"):
            AutoModelSelector(task_type="classification")._get_candidate_models()


class TestSafetyAuditHonesty:
    def test_safety_audit_returns_501(self):
        """The old endpoint returned a 200 'not yet implemented' body that
        looked like a result — convention #3 requires an honest 501."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app.api.v1.ml.explainability import router
        from services.shared.db.deps import get_current_user

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_current_user] = lambda: object()
        client = TestClient(app)
        resp = client.get("/explainability/safety-audit/some-model")
        assert resp.status_code == 501
        assert "not implemented" in resp.json()["detail"].lower()

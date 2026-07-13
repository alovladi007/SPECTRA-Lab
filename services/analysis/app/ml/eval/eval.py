"""Model evaluation for the ML explainability endpoints.

Phase 1.3 of the production plan. This module previously held an RLHF-style
LLM eval script (transformers win-rate tournament over prompt files against
"policy checkpoints") copy-pasted from an unrelated project, plus a
``ModelEvaluator`` "stub for API compatibility" whose signature didn't match
its ONLY caller (api/v1/ml/explainability.py) — every evaluation request
died with a TypeError after auth. The LLM script is gone; this is the real
evaluator, matching the call site exactly.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluate a fitted sklearn-style model against a labeled CSV dataset.

    Signature mirrors the explainability endpoint's construction:
    ``ModelEvaluator(model=…, data_path=…, target_column=…, model_type=…,
    output_dir=…)`` followed by ``.evaluate()``.
    """

    def __init__(
        self,
        model: Any,
        data_path: str,
        target_column: str,
        model_type: str = "regression",
        output_dir: str = "evaluation_results",
    ):
        if model_type not in ("regression", "classification"):
            raise ValueError(
                f"model_type must be 'regression' or 'classification', got {model_type!r}"
            )
        self.model = model
        self.data_path = data_path
        self.target_column = target_column
        self.model_type = model_type
        self.output_dir = Path(output_dir)

    # -- pieces ----------------------------------------------------------

    def _load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        df = pd.read_csv(self.data_path)
        if self.target_column not in df.columns:
            raise ValueError(
                f"target column {self.target_column!r} not in dataset "
                f"(columns: {list(df.columns)})"
            )
        y = df[self.target_column]
        X = df.drop(columns=[self.target_column])
        # Models are trained on numeric features; keep the numeric view.
        X = X.select_dtypes(include=[np.number])
        if X.empty:
            raise ValueError("dataset has no numeric feature columns")
        return X, y

    def _metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        if self.model_type == "regression":
            from sklearn.metrics import (
                mean_absolute_error,
                mean_squared_error,
                r2_score,
            )

            mse = mean_squared_error(y_true, y_pred)
            return {
                "r2": float(r2_score(y_true, y_pred)),
                "rmse": float(np.sqrt(mse)),
                "mse": float(mse),
                "mae": float(mean_absolute_error(y_true, y_pred)),
            }
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
        )

        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_weighted": float(
                precision_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "recall_weighted": float(
                recall_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }

    def _feature_importance(self, feature_names: list[str]) -> Dict[str, float]:
        """Importance from the model itself: tree ensembles expose
        ``feature_importances_``, linear models ``coef_``. Empty dict when
        the estimator provides neither (honest absence, not fabrication)."""
        raw: Optional[np.ndarray] = None
        if hasattr(self.model, "feature_importances_"):
            raw = np.asarray(self.model.feature_importances_, dtype=float)
        elif hasattr(self.model, "coef_"):
            coef = np.asarray(self.model.coef_, dtype=float)
            raw = np.abs(coef if coef.ndim == 1 else coef.mean(axis=0))
        if raw is None or len(raw) != len(feature_names):
            return {}
        total = float(raw.sum()) or 1.0
        pairs = sorted(zip(feature_names, raw), key=lambda kv: kv[1], reverse=True)
        return {name: float(v / total) for name, v in pairs}

    # -- entry point -------------------------------------------------------

    def evaluate(self) -> Dict[str, Any]:
        X, y = self._load_data()
        y_pred = self.model.predict(X.values)

        metrics = self._metrics(np.asarray(y), np.asarray(y_pred))
        residuals = (
            (np.asarray(y, dtype=float) - np.asarray(y_pred, dtype=float)).tolist()
            if self.model_type == "regression"
            else []
        )
        importance = self._feature_importance(list(X.columns))

        self.output_dir.mkdir(parents=True, exist_ok=True)
        report_path = (
            self.output_dir / f"evaluation_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        )
        report = {
            "data_path": self.data_path,
            "target_column": self.target_column,
            "model_type": self.model_type,
            "model_class": type(self.model).__name__,
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "metrics": metrics,
            "feature_importance": importance,
            "generated_at": datetime.utcnow().isoformat(),
        }
        report_path.write_text(json.dumps(report, indent=2))
        logger.info("Evaluation report written to %s", report_path)

        return {
            "metrics": metrics,
            "predictions": np.asarray(y_pred, dtype=float).tolist(),
            "residuals": residuals,
            "feature_importance": importance,
            "report_path": str(report_path),
        }

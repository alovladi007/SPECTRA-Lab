"""Regression coverage for rare manufacturing outcomes and outer holdouts."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from app.ml.automl.model_selection.auto_selector import AutoModelSelector
from app.ml.data.data_handler import SemiconductorDataProcessor, load_semiconductor_data


def test_test_extremes_cannot_shift_training(tmp_path):
    f = tmp_path / "data.csv"
    df = pd.DataFrame({"label": np.arange(100), "signal": np.arange(100, dtype=float)})
    df.loc[1, "signal"] = np.nan
    df.to_csv(f, index=False)
    before = load_semiconductor_data(f, target_column="label")
    _, test = train_test_split(df, test_size=0.2, random_state=42)
    df.loc[test.index, "signal"] = 1e8
    df.to_csv(f, index=False)
    after = load_semiconductor_data(f, target_column="label")
    np.testing.assert_allclose(before[0], after[0])
    np.testing.assert_allclose(before[1], after[1])
    assert after[2].min() > 1000
    assert sorted(np.concatenate(after[3:])) == list(range(100))
    with pytest.raises(ValueError, match="target column"):
        load_semiconductor_data(f, target_column="missing")


def test_never_interpolate_labels_or_remove_rare_defects():
    df = pd.DataFrame({"reading": [2] * 10, "defect": [0] * 8 + [1, None]}, index=[3] * 10)
    proc = SemiconductorDataProcessor(handle_missing="median")
    X, y = proc.fit_transform(df, "defect")
    assert len(X) == 9 and sum(y) == 1
    assert proc.transform(pd.DataFrame({"reading": [None, 2000.0]}))[0, 0] == 0


def test_zero_score_and_missing_test_are_distinct():
    selector = AutoModelSelector(metric="rmse", algorithms=["Ridge"], cv_folds=2)
    assert selector._get_scoring_metric() == "neg_root_mean_squared_error"
    x = np.arange(20).reshape(-1, 1)
    y = np.ones(20)
    assert selector.fit(x, y, x, y)["all_candidates"][0]["test_score"] == 0
    assert selector.fit(x, y)["all_candidates"][0]["test_score"] is None

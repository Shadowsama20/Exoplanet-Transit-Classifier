"""Offline contract and end-to-end tests; all artifacts stay in temporary directories."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.fetch_nasa_kepler import clean, download_koi_table
from src.config import FEATURE_COLUMNS
from src.data_loader import build_preprocessor, load_raw

FIXTURE = Path(__file__).parent / "fixtures" / "kepler.csv"


def test_load_preserves_missing_features_and_drops_unlabelled(tmp_path):
    frame = pd.read_csv(FIXTURE)
    frame.loc[0, "koi_depth"] = np.nan
    frame.loc[1, "label"] = np.nan
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    x, y = load_raw(path)
    assert len(y) == len(frame) - 1
    assert np.isnan(x.loc[0, "koi_depth"])
    assert list(x.columns) == FEATURE_COLUMNS


@pytest.mark.parametrize("label", [0.5, 2, -1, "planet"])
def test_reject_invalid_labels(tmp_path, label):
    frame = pd.read_csv(FIXTURE).astype({"label": object})
    frame.loc[0, "label"] = label
    path = tmp_path / "invalid.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="binary labels"):
        load_raw(path)


def test_missing_file_and_columns(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_nasa_kepler"):
        load_raw(tmp_path / "absent.csv")
    path = tmp_path / "bad.csv"
    pd.DataFrame({"label": [0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing expected columns"):
        load_raw(path)


def test_preprocessor_uses_training_median_only():
    train = pd.DataFrame({c: [1.0, 3.0, np.nan] for c in FEATURE_COLUMNS})
    processor = build_preprocessor().fit(train)
    before = processor.named_steps["impute"].statistics_.copy()
    result = processor.transform(pd.DataFrame({c: [np.nan, 1000.0] for c in FEATURE_COLUMNS}))
    np.testing.assert_allclose(before, [2.0] * 5)
    np.testing.assert_allclose(result[0], [0.0] * 5)
    np.testing.assert_array_equal(processor.named_steps["impute"].statistics_, before)


def test_nasa_label_mapping():
    frame = pd.DataFrame(
        {
            **{c: [1, 2, 3] for c in FEATURE_COLUMNS},
            "koi_disposition": ["CONFIRMED", "FALSE POSITIVE", "CANDIDATE"],
        }
    )
    result = clean(frame)
    assert result.label.tolist() == [1, 0]
    assert "koi_disposition" not in result


def test_download_propagates_http_failure(monkeypatch):
    import requests

    class Response:
        def raise_for_status(self):
            raise requests.HTTPError("archive unavailable")

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    with pytest.raises(requests.HTTPError):
        download_koi_table()


def test_train_evaluate_and_predict(tmp_path, monkeypatch):
    import app
    from src import evaluate, train

    model = tmp_path / "model.joblib"
    preprocessor = tmp_path / "preprocessor.joblib"
    monkeypatch.setattr(train, "load_raw", lambda: load_raw(FIXTURE))
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(train, "MODEL_PATH", model)
    monkeypatch.setattr(train, "PREPROCESSOR_PATH", preprocessor)
    train.main()
    assert set(joblib.load(model).classes_) == {0, 1}
    for name, value in [
        ("MODEL_PATH", model),
        ("PREPROCESSOR_PATH", preprocessor),
        ("RESULTS_DIR", tmp_path),
        ("ROC_PATH", tmp_path / "roc.png"),
        ("IMPORTANCE_PATH", tmp_path / "importance.png"),
    ]:
        monkeypatch.setattr(evaluate, name, value)
    monkeypatch.setattr(evaluate, "load_raw", lambda: load_raw(FIXTURE))
    evaluate.main()
    assert (tmp_path / "roc.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "importance.png").read_bytes().startswith(b"\x89PNG")
    monkeypatch.setattr(app, "MODEL_PATH", model)
    monkeypatch.setattr(app, "PREPROCESSOR_PATH", preprocessor)
    app.load_artifacts.cache_clear()
    try:
        prediction, probabilities = app.predict(10, 3, 500, 2.3, 800)
        assert prediction in probabilities
        assert sum(probabilities.values()) == pytest.approx(1)
        assert all(0 <= p <= 1 for p in probabilities.values())
        assert app.build_interface() is not None
    finally:
        app.load_artifacts.cache_clear()


@pytest.mark.parametrize(
    "values", [(1, 2), (None, 1, 2, 3, 4), (-1, 2, 3, 4, 5), (float("inf"), 1, 2, 3, 4)]
)
def test_prediction_validation(values):
    import app

    with pytest.raises(ValueError):
        app.predict(*values)


def test_missing_model_has_actionable_error(tmp_path, monkeypatch):
    import app

    monkeypatch.setattr(app, "MODEL_PATH", tmp_path / "missing.joblib")
    app.load_artifacts.cache_clear()
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        app.load_artifacts()

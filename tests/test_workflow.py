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
            "kepid": [100, 100, 200],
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

    monkeypatch.setattr("src.calibration.N_ESTIMATORS", 10)
    monkeypatch.setattr(train, "N_ESTIMATORS", 10)

    model = tmp_path / "model.joblib"
    preprocessor = tmp_path / "preprocessor.joblib"
    monkeypatch.setattr(train, "load_raw", lambda: load_raw(FIXTURE))
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(train, "MODEL_PATH", model)
    monkeypatch.setattr(train, "PREPROCESSOR_PATH", preprocessor)
    monkeypatch.setattr(train, "DATA_PATH", FIXTURE)
    monkeypatch.setattr(train, "METADATA_PATH", tmp_path / "metadata.json")
    train.main()
    assert set(joblib.load(model).classes_) == {0, 1}
    for name, value in [
        ("MODEL_PATH", model),
        ("METADATA_PATH", tmp_path / "metadata.json"),
        ("DATA_PATH", FIXTURE),
        ("PREPROCESSOR_PATH", preprocessor),
        ("RESULTS_DIR", tmp_path),
        ("ROC_PATH", tmp_path / "roc.png"),
        ("IMPORTANCE_PATH", tmp_path / "importance.png"),
    ]:
        monkeypatch.setattr(evaluate, name, value)
    monkeypatch.setattr(evaluate, "load_raw", lambda: load_raw(FIXTURE))
    evaluate.main()
    import json

    report = json.loads((tmp_path / "metadata.json").read_text())
    assert report["dataset"]["rows"] == 80
    assert report["training"]["train_rows"] == 64
    assert report["training"]["shared_stars"] == 0
    assert report["training"]["group_column"] == "kepid"
    assert report["features"] == FEATURE_COLUMNS
    scores = json.loads((tmp_path / "metrics.json").read_text())
    assert scores["audit"]["shared_stars"] == 0
    assert 0 <= scores["brier_score"] <= 1
    assert sum(map(sum, scores["confusion_matrix"])) == 16
    assert (tmp_path / "calibration.png").exists()
    assert (tmp_path / "roc.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "importance.png").read_bytes().startswith(b"\x89PNG")
    monkeypatch.setattr(app, "METADATA_PATH", tmp_path / "metadata.json")
    monkeypatch.setattr(app, "MODEL_PATH", model)
    monkeypatch.setattr(app, "PREPROCESSOR_PATH", preprocessor)
    app.load_artifacts.cache_clear()
    try:
        prediction, probabilities = app.predict(10, 3, 500, 2.3, 800)
        assert prediction in probabilities
        assert sum(probabilities.values()) == pytest.approx(1)
        assert all(0 <= p <= 1 for p in probabilities.values())
        ui_result = app.predict_for_ui(10, 3, 500, 2.3, 800)
        assert report["model_version"] in ui_result[2]
        assert app.build_interface() is not None
        changed_data = tmp_path / "changed.csv"
        changed_data.write_bytes(FIXTURE.read_bytes() + b"\n")
        monkeypatch.setattr(evaluate, "DATA_PATH", changed_data)
        with pytest.raises(ValueError, match="Dataset changed"):
            evaluate.main()
        monkeypatch.setattr(evaluate, "DATA_PATH", FIXTURE)
        model.write_bytes(model.read_bytes() + b"changed")
        app.load_artifacts.cache_clear()
        with pytest.raises(ValueError, match="do not match"):
            app.load_artifacts()
        with pytest.raises(ValueError, match="do not match"):
            evaluate.main()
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


def test_ui_invalid_input_is_friendly():
    import gradio as gr

    import app

    with pytest.raises(gr.Error, match="positive number"):
        app.predict_for_ui(0, 2, 3, 4, 5)


def test_source_digest_mismatch_is_rejected(tmp_path):
    from src.reporting import provenance, write_json

    data = tmp_path / "data.csv"
    data.write_bytes(FIXTURE.read_bytes())
    write_json(data.with_suffix(".source.json"), {"sha256": "incorrect"})
    artifact = tmp_path / "model"
    artifact.write_bytes(b"fixture")
    X, y = load_raw(data)
    with pytest.raises(ValueError, match="source record"):
        provenance(data, X, y, artifact, artifact, {}, {})


def test_failed_training_preserves_previous_bundle(tmp_path, monkeypatch):
    from src import train

    monkeypatch.setattr("src.calibration.N_ESTIMATORS", 10)
    monkeypatch.setattr(train, "N_ESTIMATORS", 10)
    from src.reporting import write_json

    data = tmp_path / "data.csv"
    data.write_bytes(FIXTURE.read_bytes())
    write_json(data.with_suffix(".source.json"), {"sha256": "stale"})
    model = tmp_path / "model.joblib"
    preprocessor = tmp_path / "preprocessor.joblib"
    model.write_bytes(b"previous-model")
    preprocessor.write_bytes(b"previous-preprocessor")
    monkeypatch.setattr(train, "DATA_PATH", data)
    monkeypatch.setattr(train, "load_raw", lambda: load_raw(data))
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(train, "MODEL_PATH", model)
    monkeypatch.setattr(train, "PREPROCESSOR_PATH", preprocessor)
    monkeypatch.setattr(train, "METADATA_PATH", tmp_path / "metadata.json")
    with pytest.raises(ValueError, match="source record"):
        train.main()
    assert model.read_bytes() == b"previous-model"
    assert preprocessor.read_bytes() == b"previous-preprocessor"


def test_committed_deployment_bundle():
    """CI must catch missing or incompatible production artifacts too."""
    import app

    app.load_artifacts.cache_clear()
    try:
        label, scores, explanation = app.predict_for_ui(10, 3, 500, 2.3, 800)
        assert label.startswith("Predicted catalogue class:")
        assert sum(scores.values()) == pytest.approx(1)
        assert "Model " in explanation
    finally:
        app.load_artifacts.cache_clear()


def test_incompatible_model_is_not_reported_as_bad_input(monkeypatch):
    import gradio as gr

    import app

    app.load_artifacts.cache_clear()
    monkeypatch.setattr(app, "version", lambda package: "incompatible")
    try:
        with pytest.raises(RuntimeError, match="version differs"):
            app.load_artifacts()
        with pytest.raises(gr.Error, match="temporarily unavailable"):
            app.predict_for_ui(10, 3, 500, 2.3, 800)
    finally:
        app.load_artifacts.cache_clear()


def test_cached_prediction_keeps_matching_model_details(tmp_path, monkeypatch):
    import json

    import app

    metadata = json.loads(app.METADATA_PATH.read_text())
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata))
    monkeypatch.setattr(app, "METADATA_PATH", path)
    app.load_artifacts.cache_clear()
    try:
        before = app.predict_for_ui(10, 3, 500, 2.3, 800)
        metadata["model_version"] = "different-model"
        path.write_text(json.dumps(metadata))
        after = app.predict_for_ui(10, 3, 500, 2.3, 800)
        assert before == after
        assert "different-model" not in after[2]
    finally:
        app.load_artifacts.cache_clear()


@pytest.mark.parametrize(
    "values,field",
    [
        ((0, 3, 500, 2.3, 800), "Orbital period"),
        ((10, 3, None, 2.3, 800), "Transit depth"),
        ((10, 3, 500, True, 800), "Planetary radius"),
    ],
)
def test_input_errors_identify_the_field(values, field):
    import gradio as gr

    import app

    with pytest.raises(gr.Error, match=field):
        app.predict_for_ui(*values)


def test_input_controls_cannot_produce_rejected_values():
    import app

    for col in FEATURE_COLUMNS:
        _, low, high, _, default, _ = app.FEATURE_SPECS[col]
        assert 0 < low <= default <= high

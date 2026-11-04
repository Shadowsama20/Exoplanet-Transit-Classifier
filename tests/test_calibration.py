"""Calibration must keep star groups and all outer-test preprocessing separate."""

from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src import calibration
from src.data_loader import load_groups, load_raw
from src.splitting import group_split

FIXTURE = Path(__file__).parent / "fixtures" / "kepler.csv"


def test_calibration_folds_are_star_disjoint():
    X, y = load_raw(FIXTURE)
    groups = load_groups(FIXTURE, index=X.index)
    folds = calibration.calibration_folds(X, y, groups)
    seen = []
    for train, validation in folds:
        assert not set(groups.iloc[train]) & set(groups.iloc[validation])
        seen.extend(validation)
    assert sorted(seen) == list(range(len(y)))
    estimator = calibration.sigmoid_estimator(X, y, groups)
    assert isinstance(estimator.estimator, Pipeline)
    assert "preprocess" in estimator.estimator.named_steps
    assert estimator.ensemble is False


def test_selection_and_preprocessing_never_see_outer_holdout(monkeypatch):
    monkeypatch.setattr(calibration, "N_ESTIMATORS", 10)
    X, y = load_raw(FIXTURE)
    groups = load_groups(FIXTURE, index=X.index)
    train, test = group_split(X, y, groups)
    fitted_rows = []
    original = SimpleImputer.fit

    def spy(self, frame, *args, **kwargs):
        fitted_rows.append(set(frame.index))
        return original(self, frame, *args, **kwargs)

    monkeypatch.setattr(SimpleImputer, "fit", spy)
    raw, sigmoid, passthrough, report = calibration.fit_models(
        X.iloc[train], y.iloc[train], groups.iloc[train]
    )
    assert fitted_rows
    for rows in fitted_rows:
        assert rows <= set(X.iloc[train].index)
        assert not rows & set(X.iloc[test].index)
    assert report["selection_uses_outer_test"] is False
    assert report["assessment"]["shared_stars"] == 0
    assert all(fold["shared_stars"] == 0 for fold in report["final_fold_audit"])
    raw_metrics = report["assessment"]["raw"]
    sigmoid_metrics = report["assessment"]["sigmoid"]
    expected = (
        "sigmoid"
        if sigmoid_metrics["brier_score"] < raw_metrics["brier_score"]
        and sigmoid_metrics["log_loss"] <= raw_metrics["log_loss"]
        else "none"
    )
    assert report["selected_method"] == expected
    for model in [raw, sigmoid]:
        probabilities = model.predict_proba(passthrough.transform(X.iloc[test]))
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        assert len(calibration.forest_importances(model)) == 5

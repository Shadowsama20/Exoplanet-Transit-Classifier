"""Train a RandomForestClassifier on the Kepler transit data and save artifacts.

Usage (from the project root):
    python -m src.train
"""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.metrics import classification_report, roc_auc_score

from src.calibration import fit_models, score
from src.cli import run
from src.config import (
    DATA_PATH,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    N_ESTIMATORS,
    PREPROCESSOR_PATH,
)
from src.data_loader import load_groups, load_raw
from src.reporting import metrics, provenance, write_json
from src.splitting import group_split, split_record

logger = logging.getLogger(__name__)


def main() -> None:
    X, y = load_raw()
    if set(y.unique()) != {0, 1} or y.value_counts().min() < 2:
        raise ValueError("Training requires both classes with at least two rows each.")
    groups = load_groups(DATA_PATH, index=X.index)
    train, test = group_split(X, y, groups)
    X_train_raw, X_test_raw = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]
    settings = split_record(groups, train, test)
    settings["n_estimators"] = N_ESTIMATORS

    baseline, calibrated, preprocessor, calibration = fit_models(
        X_train_raw, y_train, groups.iloc[train]
    )
    model = calibrated if calibration["selected_method"] == "sigmoid" else baseline
    settings["calibration"] = calibration
    X_test = preprocessor.transform(X_test_raw)
    comparison = {
        "raw": score(baseline, X_test_raw, y_test),
        "sigmoid": score(calibrated, X_test_raw, y_test),
        "selected_method": calibration["selected_method"],
        "selection_uses_outer_test": False,
    }
    logger.info("Training-only calibration selection: %s", calibration["selected_method"])

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    logger.info("Classification report (test set):")
    logger.info(
        "%s",
        classification_report(
            y_test, y_pred, target_names=["FALSE POSITIVE", "CONFIRMED"], digits=3
        ),
    )
    logger.info("ROC-AUC (test set): %.4f", roc_auc_score(y_test, y_proba))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # Build a complete bundle before touching the currently deployed artifacts.
    with TemporaryDirectory(dir=MODELS_DIR) as staging:
        staged_model = Path(staging) / "model.joblib"
        staged_preprocessor = Path(staging) / "preprocessor.joblib"
        staged_metadata = Path(staging) / "metadata.json"
        joblib.dump(model, staged_model)
        joblib.dump(preprocessor, staged_preprocessor)
        report = provenance(
            DATA_PATH,
            X,
            y,
            staged_model,
            staged_preprocessor,
            settings,
            metrics(y_test, y_pred, y_proba),
        )
        report["calibration_comparison"] = comparison
        report["feature_ranges"] = {
            c: {"min": float(X_train_raw[c].min()), "max": float(X_train_raw[c].max())}
            for c in X.columns
        }
        report["limitations"][1] = (
            "Catalogue-class scores do not measure the probability that a planet exists. Calibration is assessed on one fixed holdout."
        )
        write_json(staged_metadata, report)
        staged_model.replace(MODEL_PATH)
        staged_preprocessor.replace(PREPROCESSOR_PATH)
        staged_metadata.replace(METADATA_PATH)
    logger.info("Model version: %s", report["model_version"])
    logger.info("Saved model to %s", MODEL_PATH)
    logger.info("Saved preprocessor to %s", PREPROCESSOR_PATH)


if __name__ == "__main__":
    run(main)

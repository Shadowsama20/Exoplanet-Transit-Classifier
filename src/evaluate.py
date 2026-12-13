"""Evaluate the saved RandomForest on the held-out test split.

Loads models/random_forest.joblib and models/preprocessor.joblib, recreates the
star-grouped split used in train.py (20% of stars held out), checks it matches the
recorded split, and writes to results/:
    metrics.json             test-set metrics and leakage audit
    calibration.png          reliability diagram of the selected model's scores
    roc_curve.png            ROC curve with AUC in the legend
    feature_importance.png   RandomForest impurity-based feature importances

Usage (from the project root):
    python -m src.evaluate
"""

import json
import logging

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")  # render to files; no display needed

import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import RocCurveDisplay, roc_auc_score  # noqa: E402

from src.calibration import forest_importances
from src.cli import run
from src.config import (  # noqa: E402
    DATA_PATH,
    METADATA_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    RESULTS_DIR,
)
from src.data_loader import FEATURE_COLUMNS, load_groups, load_raw  # noqa: E402
from src.reporting import metrics, sha256, write_json
from src.splitting import group_split, split_record

logger = logging.getLogger(__name__)
ROC_PATH = RESULTS_DIR / "roc_curve.png"
IMPORTANCE_PATH = RESULTS_DIR / "feature_importance.png"


def main() -> None:
    if not METADATA_PATH.exists():
        raise ValueError("Model metadata missing. Run python -m src.train first.")
    metadata = json.loads(METADATA_PATH.read_text())
    if metadata["dataset"]["sha256"] != sha256(DATA_PATH):
        raise ValueError("Dataset changed since training. Retrain before evaluating.")
    for path, key in [(MODEL_PATH, "model_sha256"), (PREPROCESSOR_PATH, "preprocessor_sha256")]:
        if metadata["artifacts"][key] != sha256(path):
            raise ValueError("Model artifacts do not match metadata. Retrain before evaluating.")
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # Same split as train.py, so the evaluation set is the true held-out test set.
    X, y = load_raw()
    groups = load_groups(DATA_PATH, index=X.index)
    train, test = group_split(X, y, groups)
    record = split_record(groups, train, test)
    if any(metadata["training"].get(key) != value for key, value in record.items()):
        raise ValueError("Recorded star split differs from evaluation. Retrain before evaluating.")
    X_train_raw, X_test_raw, y_test = X.iloc[train], X.iloc[test], y.iloc[test]
    X_test = preprocessor.transform(X_test_raw)  # transform only; never refit

    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    logger.info("ROC-AUC (test set): %.4f", auc)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    scores = metrics(y_test, model.predict(X_test), y_proba)
    train_rows = set(map(tuple, X_train_raw.astype(object).fillna("<missing>").to_numpy()))
    test_rows = list(map(tuple, X_test_raw.astype(object).fillna("<missing>").to_numpy()))
    scores["audit"] = {
        "duplicate_feature_rows": int(X.duplicated().sum()),
        "test_rows_matching_train_features": sum(row in train_rows for row in test_rows),
        "star_grouped_validation": True,
        "shared_stars": record["shared_stars"],
        "train_stars": record["train_stars"],
        "test_stars": record["test_stars"],
    }
    scores["calibration_comparison"] = metadata.get("calibration_comparison")
    scores["model_version"] = metadata["model_version"]
    scores["dataset_sha256"] = metadata["dataset"]["sha256"]
    scores["majority_class_accuracy"] = float(y_test.value_counts(normalize=True).max())
    write_json(RESULTS_DIR / "metrics.json", scores)

    from sklearn.calibration import CalibrationDisplay

    fig, ax = plt.subplots(figsize=(6, 6))
    CalibrationDisplay.from_predictions(y_test, y_proba, n_bins=10, ax=ax, name="Selected model")
    ax.set_title("Reliability of selected catalogue-class scores")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "calibration.png", dpi=150)
    plt.close(fig)

    # ROC curve
    fig, ax = plt.subplots(figsize=(6, 6))
    RocCurveDisplay.from_predictions(
        y_test, y_proba, name="RandomForest", ax=ax, plot_chance_level=True
    )
    ax.set_title("ROC Curve (test set)")
    fig.tight_layout()
    fig.savefig(ROC_PATH, dpi=150)
    plt.close(fig)

    # Feature importance. The preprocessor keeps column order, so the importances
    # line up with FEATURE_COLUMNS.
    importances = pd.Series(forest_importances(model), index=FEATURE_COLUMNS).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    importances.plot.barh(ax=ax, color="steelblue")
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("Feature Importance")
    fig.tight_layout()
    fig.savefig(IMPORTANCE_PATH, dpi=150)
    plt.close(fig)

    logger.info("Saved ROC curve to %s", ROC_PATH)
    logger.info("Saved feature importance chart to %s", IMPORTANCE_PATH)


if __name__ == "__main__":
    run(main)

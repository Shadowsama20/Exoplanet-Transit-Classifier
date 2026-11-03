"""Train a RandomForestClassifier on the Kepler transit data and save artifacts.

Usage (from the project root):
    python -m src.train
"""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from src.cli import run
from src.config import (
    DATA_PATH,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    N_ESTIMATORS,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import build_preprocessor, load_raw
from src.reporting import metrics, provenance, write_json

logger = logging.getLogger(__name__)


def main() -> None:
    X, y = load_raw()
    if set(y.unique()) != {0, 1} or y.value_counts().min() < 2:
        raise ValueError("Training requires both classes with at least two rows each.")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Fit the imputer and scaler on training features only, then apply the
    # same fitted transform to the test features to avoid data leakage.
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)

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
            {
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "n_estimators": N_ESTIMATORS,
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "split": "stratified random candidates",
            },
            metrics(y_test, y_pred, y_proba),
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

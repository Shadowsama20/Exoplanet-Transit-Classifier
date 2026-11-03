"""Train a RandomForestClassifier on the Kepler transit data and save artifacts.

Usage (from the project root):
    python -m src.train
"""

import logging

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from src.cli import run
from src.config import (
    MODEL_PATH,
    MODELS_DIR,
    N_ESTIMATORS,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import build_preprocessor, load_raw

logger = logging.getLogger(__name__)


def main() -> None:
    X, y = load_raw()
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
    joblib.dump(model, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    logger.info("Saved model to %s", MODEL_PATH)
    logger.info("Saved preprocessor to %s", PREPROCESSOR_PATH)


if __name__ == "__main__":
    run(main)

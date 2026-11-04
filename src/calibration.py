"""Training-only calibration selection with preprocessing inside grouped folds.

The outer holdout is never passed here. Method, folds and selection criteria are
fixed before any new holdout comparison is inspected.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import N_ESTIMATORS, RANDOM_STATE
from src.data_loader import build_preprocessor
from src.reporting import metrics
from src.splitting import group_split

CALIBRATION_FOLDS = 5


def base_estimator():
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            (
                "forest",
                RandomForestClassifier(
                    n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
                ),
            ),
        ]
    )


def calibration_folds(X, y, groups):
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("Calibration features, labels and stars must be aligned.")
    if groups.nunique() < CALIBRATION_FOLDS:
        raise ValueError(f"Calibration requires at least {CALIBRATION_FOLDS} training stars.")
    folds = list(
        StratifiedGroupKFold(
            n_splits=CALIBRATION_FOLDS, shuffle=True, random_state=RANDOM_STATE
        ).split(X, y, groups)
    )
    for train, validation in folds:
        if set(groups.iloc[train]) & set(groups.iloc[validation]):
            raise ValueError("A star overlaps a calibration fold.")
        if set(y.iloc[train]) != {0, 1} or set(y.iloc[validation]) != {0, 1}:
            raise ValueError(
                "Each fixed calibration fold requires both classes. Add training data; do not tune the seed."
            )
    return folds


def calibrated_estimator(X, y, groups, method="sigmoid"):
    # ensemble=False uses out-of-fold scores for calibration and refits the base
    # pipeline on all supplied training rows. No outer preprocessor is fitted.
    return CalibratedClassifierCV(
        estimator=base_estimator(),
        method=method,
        cv=calibration_folds(X, y, groups),
        ensemble=False,
        n_jobs=1,
    )


def sigmoid_estimator(X, y, groups):
    return calibrated_estimator(X, y, groups, "sigmoid")


def choose_method(scores):
    """Reject worse log loss even if squared error improves; ties prefer simpler sigmoid."""
    eligible = [
        name
        for name in ("sigmoid", "isotonic")
        if scores[name]["brier_score"] < scores["raw"]["brier_score"]
        and scores[name]["log_loss"] <= scores["raw"]["log_loss"]
    ]
    return min(eligible, key=lambda name: scores[name]["brier_score"]) if eligible else "none"


def score(model, X, y):
    return metrics(y, model.predict(X), model.predict_proba(X)[:, 1])


def fit_models(X, y, groups):
    """Choose with a separate assessment inside training; fit candidates for reporting."""
    fit, assess = group_split(X, y, groups)
    X_fit, y_fit, groups_fit = X.iloc[fit], y.iloc[fit], groups.iloc[fit]
    assessment_scores = {}
    for method in ("raw", "sigmoid", "isotonic"):
        estimator = (
            base_estimator()
            if method == "raw"
            else calibrated_estimator(X_fit, y_fit, groups_fit, method)
        )
        estimator.fit(X_fit, y_fit)
        assessment_scores[method] = score(estimator, X.iloc[assess], y.iloc[assess])
    selected = choose_method(assessment_scores)
    # Selection is complete before fitting/reporting on the outer holdout.
    models = {}
    for method in ("raw", "sigmoid", "isotonic"):
        estimator = (
            base_estimator() if method == "raw" else calibrated_estimator(X, y, groups, method)
        )
        models[method] = estimator.fit(X, y)
    folds = calibration_folds(X, y, groups)
    report = {
        "selected_method": selected,
        "candidate_methods": ["sigmoid", "isotonic"],
        "folds": CALIBRATION_FOLDS,
        "ensemble": False,
        "preprocessing": "fitted inside each calibration fold",
        "selection_rule": "strictly lower Brier score and no higher log loss on training-only assessment stars",
        "selection_uses_outer_test": False,
        "assessment": {
            "fit_rows": len(fit),
            "assessment_rows": len(assess),
            "fit_stars": int(groups.iloc[fit].nunique()),
            "assessment_stars": int(groups.iloc[assess].nunique()),
            "fit_positions": np.asarray(fit).tolist(),
            "assessment_positions": np.asarray(assess).tolist(),
            "shared_stars": len(set(groups.iloc[fit]) & set(groups.iloc[assess])),
            **assessment_scores,
        },
        "final_fold_audit": [
            {
                "fit_rows": len(t),
                "validation_rows": len(v),
                "shared_stars": len(set(groups.iloc[t]) & set(groups.iloc[v])),
            }
            for t, v in folds
        ],
    }
    # Preserve the two-file inference API while the full preprocessing pipeline
    # lives inside the model, preventing calibration-fold preprocessing leakage.
    passthrough = FunctionTransformer(validate=False).fit(X)
    return models, passthrough, report


def forest_importances(model):
    if isinstance(model, CalibratedClassifierCV):
        return model.calibrated_classifiers_[0].estimator.named_steps["forest"].feature_importances_
    if isinstance(model, Pipeline):
        return model.named_steps["forest"].feature_importances_
    return model.feature_importances_

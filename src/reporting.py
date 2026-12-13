"""Versioned model provenance and evaluation summaries."""

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def metrics(y, predictions, probabilities):
    return {
        "accuracy": accuracy_score(y, predictions),
        "roc_auc": roc_auc_score(y, probabilities),
        "brier_score": brier_score_loss(y, probabilities),
        "log_loss": log_loss(y, probabilities, labels=[0, 1]),
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y, predictions, labels=[0, 1], output_dict=True, zero_division=0
        ),
    }


def provenance(data_path, X, y, model_path, preprocessor_path, settings, scores):
    from src.config import FEATURE_COLUMNS, PROJECT_ROOT

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=PROJECT_ROOT,
                text=True,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    data_path = Path(data_path)
    digest = sha256(data_path)
    source_path = data_path.with_suffix(".source.json")
    source = json.loads(source_path.read_text()) if source_path.exists() else None
    if source and source.get("sha256") != digest:
        raise ValueError(
            "Dataset source record does not match CSV. Download again or remove stale source record."
        )
    return {
        "schema_version": 1,
        "model_version": sha256(model_path)[:12],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "code": {
            "commit": commit,
            "working_tree_dirty": dirty,
            "source_sha256": {
                str(f.relative_to(PROJECT_ROOT)): sha256(f)
                for f in sorted(
                    [
                        *PROJECT_ROOT.glob("src/*.py"),
                        *PROJECT_ROOT.glob("scripts/*.py"),
                        PROJECT_ROOT / "app.py",
                    ]
                )
            },
        },
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "joblib"]},
        "features": FEATURE_COLUMNS,
        "labels": {"0": "FALSE POSITIVE", "1": "CONFIRMED"},
        "dataset": {
            "file": data_path.name,
            "sha256": digest,
            "source": source,
            "rows": len(y),
            "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
            "missing_counts": {k: int(v) for k, v in X.isna().sum().items()},
        },
        "training": settings,
        "artifacts": {
            "model_sha256": sha256(model_path),
            "preprocessor_sha256": sha256(preprocessor_path),
        },
        "test_metrics": scores,
        "feature_ranges": {
            c: {"min": float(X[c].min()), "max": float(X[c].max())} for c in FEATURE_COLUMNS
        },
        "limitations": [
            "A star-disjoint catalogue holdout is not independent telescope or external validation.",
            "Catalogue-class scores do not measure the probability that a planet exists. "
            "Calibration is assessed on one fixed holdout.",
            "KOI catalogue features and labels may encode selection effects.",
        ],
    }

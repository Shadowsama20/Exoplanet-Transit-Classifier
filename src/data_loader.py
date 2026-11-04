"""Load the Kepler transit dataset, impute missing values and scale features."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PATH as DEFAULT_PATH
from src.config import FEATURE_COLUMNS, GROUP_COLUMN, TARGET_COLUMN


def load_raw(path: str | Path = DEFAULT_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Read the CSV and return (features, target) without any preprocessing."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run python -m scripts.fetch_nasa_kepler."
        )
    df = pd.read_csv(path)

    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns in {path}: {missing}")

    # Rows without a label cannot be used for supervised training.
    df = df.dropna(subset=[TARGET_COLUMN])

    X = df[FEATURE_COLUMNS].astype(float)
    if df.empty or not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Dataset must contain rows with binary labels 0 or 1.")
    if not np.isfinite(X.to_numpy()[~X.isna().to_numpy()]).all():
        raise ValueError("Features must be finite numbers or missing values.")
    if X.isna().all().any():
        raise ValueError("Each feature must contain at least one observed value.")
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def load_groups(path: str | Path = DEFAULT_PATH, *, index=None) -> pd.Series:
    """Read star identifiers aligned to labelled rows, never as model features."""
    df = pd.read_csv(path)
    if GROUP_COLUMN not in df.columns:
        raise ValueError(
            "Dataset has no kepid star IDs. Run python -m scripts.fetch_nasa_kepler again."
        )
    df = df.dropna(subset=[TARGET_COLUMN])
    if index is not None and not df.index.equals(index):
        raise ValueError("Star IDs and feature rows are not aligned.")
    ids = pd.to_numeric(df[GROUP_COLUMN], errors="coerce")
    if ids.isna().any() or (ids <= 0).any() or (ids % 1 != 0).any():
        raise ValueError("Every labelled row must have a positive integer kepid star ID.")
    return ids.astype("int64")


def build_preprocessor() -> Pipeline:
    """Median-impute missing feature values, then standardise to zero mean and unit variance.

    Fit this on training data only, then reuse it with transform() on other data
    to avoid leaking test-set statistics.
    """
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )


def load_kepler_data(
    path: str | Path = DEFAULT_PATH,
) -> tuple[pd.DataFrame, pd.Series, Pipeline]:
    """Load, impute and scale the dataset.

    Returns
    -------
    X : DataFrame of imputed, scaled features (columns = FEATURE_COLUMNS)
    y : Series of binary labels (1 = CONFIRMED, 0 = FALSE POSITIVE)
    preprocessor : fitted Pipeline, reusable on new data via .transform()
    """
    X_raw, y = load_raw(path)

    preprocessor = build_preprocessor()
    X_scaled = preprocessor.fit_transform(X_raw)

    X = pd.DataFrame(X_scaled, columns=FEATURE_COLUMNS, index=X_raw.index)
    return X, y, preprocessor


if __name__ == "__main__":
    X, y, _ = load_kepler_data()
    print(X.describe().round(3).to_string())
    print(y.value_counts().to_string())

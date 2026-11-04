"""Deterministic star-disjoint holdout; star IDs never enter preprocessing."""

import hashlib
import json

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.config import GROUP_COLUMN, RANDOM_STATE, SPLIT_METHOD, TEST_SIZE


def group_split(X, y, groups):
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("Features, labels and star IDs must be aligned.")
    if groups.isna().any() or groups.nunique() < 2:
        raise ValueError("At least two distinct stars with non-missing IDs are required.")
    train, test = next(
        GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE).split(
            X, y, groups
        )
    )
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise ValueError("A star appears in both training and testing.")
    if set(y.iloc[train]) != {0, 1} or set(y.iloc[test]) != {0, 1}:
        raise ValueError(
            "The fixed star-grouped split needs both classes in training and testing. Do not tune the seed on test performance."
        )
    return train, test


def split_record(groups, train, test):
    def digest(values):
        return hashlib.sha256(json.dumps(sorted(map(int, set(values)))).encode()).hexdigest()

    return {
        "split": SPLIT_METHOD,
        "group_column": GROUP_COLUMN,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_stars": int(groups.iloc[train].nunique()),
        "test_stars": int(groups.iloc[test].nunique()),
        "shared_stars": len(set(groups.iloc[train]) & set(groups.iloc[test])),
        "train_star_ids_sha256": digest(groups.iloc[train]),
        "test_star_ids_sha256": digest(groups.iloc[test]),
        "test_positions": np.asarray(test).tolist(),
    }

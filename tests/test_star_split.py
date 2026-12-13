"""Star identities are bookkeeping, never predictor inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.fetch_nasa_kepler import build_query, clean
from src.config import FEATURE_COLUMNS
from src.data_loader import load_groups, load_raw
from src.splitting import group_split

FIXTURE = Path(__file__).parent / "fixtures" / "kepler.csv"


def test_fixed_split_keeps_related_candidates_together():
    X, y = load_raw(FIXTURE)
    groups = load_groups(FIXTURE, index=X.index)
    train, test = group_split(X, y, groups)
    assert not set(groups.iloc[train]) & set(groups.iloc[test])
    assert set(train) | set(test) == set(range(len(y)))
    assert not set(train) & set(test)
    assert list(X.columns) == FEATURE_COLUMNS
    assert "kepid" not in X
    train_again, test_again = group_split(X, y, groups)
    np.testing.assert_array_equal(train, train_again)
    np.testing.assert_array_equal(test, test_again)


def test_group_ids_follow_labelled_rows(tmp_path):
    frame = pd.read_csv(FIXTURE)
    frame.loc[1, "label"] = np.nan
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    X, y = load_raw(path)
    groups = load_groups(path, index=X.index)
    assert groups.index.equals(y.index)
    assert 1 not in groups.index


@pytest.mark.parametrize("invalid", [None, -2, 0, 12.5, "invalid"])
def test_invalid_star_id_is_rejected(tmp_path, invalid):
    frame = pd.read_csv(FIXTURE).astype({"kepid": object})
    frame.loc[0, "kepid"] = invalid
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="kepid"):
        load_groups(path)


def test_old_dataset_needs_refetch(tmp_path):
    frame = pd.read_csv(FIXTURE).drop(columns="kepid")
    path = tmp_path / "old.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="fetch_nasa_kepler"):
        load_groups(path)


def test_downloader_retains_star_ids():
    assert "kepid" in build_query()
    frame = pd.DataFrame(
        {
            **{c: [1, 2] for c in FEATURE_COLUMNS},
            "kepid": [123, 123],
            "koi_disposition": ["CONFIRMED", "FALSE POSITIVE"],
        }
    )
    assert clean(frame).kepid.tolist() == [123, 123]
    with pytest.raises(ValueError, match="kepid"):
        clean(frame.drop(columns="kepid"))


def test_degenerate_groups_are_rejected():
    X, y = load_raw(FIXTURE)
    with pytest.raises(ValueError, match="two distinct stars"):
        group_split(X, y, pd.Series(1, index=X.index))
    with pytest.raises(ValueError, match="aligned"):
        group_split(X, y, pd.Series(range(len(y)), index=X.index[::-1]))


def test_comparison_records_overlapping_candidate_split(monkeypatch):
    from src import compare_validation

    monkeypatch.setattr(compare_validation, "N_ESTIMATORS", 10)
    X, y = load_raw(FIXTURE)
    groups = load_groups(FIXTURE, index=X.index)
    report = compare_validation.compare(X, y, groups)
    assert report["star_grouped"]["shared_stars"] == 0
    assert report["candidate_random"]["shared_stars"] > 0
    assert report["star_grouped"]["test_rows"] > 0


def test_mock_dataset_supports_star_grouped_training(tmp_path):
    from scripts.generate_mock_kepler import generate

    frame = generate(400, np.random.default_rng(0))
    path = tmp_path / "mock.csv"
    frame.to_csv(path, index=False)
    X, y = load_raw(path)
    groups = load_groups(path, index=X.index)
    train, test = group_split(X, y, groups)
    assert "kepid" not in X.columns
    assert groups.nunique() < len(groups)  # some stars host several candidates
    assert not set(groups.iloc[train]) & set(groups.iloc[test])

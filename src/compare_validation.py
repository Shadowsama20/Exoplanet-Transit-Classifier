"""Compare fixed candidate-random and star-grouped splits on identical data.

This comparison does not tune the seed, model, or decision threshold. It does not
replace the deployment model or use the held-out results to select a winner.
"""

import logging

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.cli import run
from src.config import DATA_PATH, N_ESTIMATORS, RANDOM_STATE, RESULTS_DIR, TEST_SIZE
from src.data_loader import build_preprocessor, load_groups, load_raw
from src.reporting import metrics, sha256, write_json
from src.splitting import group_split


def compare(X, y, groups):
    candidate_train, candidate_test = train_test_split(
        list(range(len(y))), test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    grouped_train, grouped_test = group_split(X, y, groups)
    report = {}
    for name, train, test in [
        ("candidate_random", candidate_train, candidate_test),
        ("star_grouped", grouped_train, grouped_test),
    ]:
        preprocessor = build_preprocessor()
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
        )
        model.fit(preprocessor.fit_transform(X.iloc[train]), y.iloc[train])
        held_out = preprocessor.transform(X.iloc[test])
        scores = metrics(y.iloc[test], model.predict(held_out), model.predict_proba(held_out)[:, 1])
        scores.update(
            {
                "train_rows": len(train),
                "test_rows": len(test),
                "train_stars": int(groups.iloc[train].nunique()),
                "test_stars": int(groups.iloc[test].nunique()),
                "shared_stars": len(set(groups.iloc[train]) & set(groups.iloc[test])),
            }
        )
        report[name] = scores
    report["accuracy_difference_percentage_points"] = 100 * (
        report["star_grouped"]["accuracy"] - report["candidate_random"]["accuracy"]
    )
    report["notes"] = [
        "Identical data, preprocessing, model settings and fixed seed; different held-out rows.",
        "GroupShuffleSplit holds out 20% of stars; the fraction of candidate rows may differ.",
        "A single split is not a confidence interval or external validation.",
        "No hyperparameters or seeds were selected using these holdout results.",
    ]
    return report


def main():
    X, y = load_raw(DATA_PATH)
    groups = load_groups(DATA_PATH, index=X.index)
    report = compare(X, y, groups)
    report["dataset_sha256"] = sha256(DATA_PATH)
    report["settings"] = {
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
    }
    write_json(RESULTS_DIR / "validation_comparison.json", report)
    logging.info(
        "Candidate-random accuracy %.4f, shared stars %s",
        report["candidate_random"]["accuracy"],
        report["candidate_random"]["shared_stars"],
    )
    logging.info(
        "Star-grouped accuracy %.4f, shared stars %s",
        report["star_grouped"]["accuracy"],
        report["star_grouped"]["shared_stars"],
    )


if __name__ == "__main__":
    run(main)

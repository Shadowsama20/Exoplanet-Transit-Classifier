# Model card: Kepler catalogue classifier

## Intended use

An educational demonstration of supervised classification on NASA Kepler Objects
of Interest (KOI) catalogue features. It predicts which of two historical catalogue
classes the supplied measurements resemble. It cannot confirm a planet or replace
astronomical follow-up. It has not been validated for scientific discovery,
other telescopes, future surveys, or decisions about individual stars.

## Model and data

- Model version: `5289f37d7180` (first 12 characters of model SHA-256).
- Training time (UTC): `2026-11-03T19:26:25.951045+00:00`.
- Source: NASA Exoplanet Archive cumulative KOI table; confirmed and false-positive rows only.
- Label mapping: 1 = CONFIRMED; 0 = FALSE POSITIVE. Unlabelled candidates are excluded.
- Rows: 7,587 (2,748 confirmed; 4,839 false positive).
- Dataset SHA-256: `38663a48af7e52b892d7d34fe83478a5dbcf2d9a287cab48977d370b53f23cdc`.
- Inputs: orbital period, transit duration, depth, planetary radius, equilibrium temperature.
- Method: training-median imputation, StandardScaler, 300-tree RandomForest, seed 42.
- Validation: stratified random candidate split, 6,069 training and 1,518 held-out rows.

Exact download URL, query, timestamp, data hash, code/source hashes, library versions,
model hashes, missing-value counts, and split settings are in
[`models/metadata.json`](../models/metadata.json). Training was run from a modified
working tree; its source hashes identify the actual training code. An unchanged
seed and data do not guarantee identical artifacts across library versions.

## Held-out results

| Metric | Result |
| --- | ---: |
| Accuracy | 89.66% |
| Majority-class baseline accuracy | 63.77% |
| ROC-AUC | 0.9575 |
| Confirmed-class precision | 84.29% |
| Confirmed-class recall | 87.82% |
| Brier score (lower is better; 0 is perfect) | 0.0768 |
| Log loss (lower is better) | 0.2507 |

| Actual class | Predicted false positive | Predicted confirmed |
| --- | ---: | ---: |
| False positive | 878 | 90 |
| Confirmed | 67 | 483 |

These are a single split's results, not confidence intervals. Tests on synthetic
fixtures validate the software, not these scientific performance claims.

The [saved evaluation report](evaluation.json) contains the machine-readable results.

![Reliability diagram for the uncalibrated model scores](calibration.png)

## Reliability and leakage review

Preprocessing is fitted on training data only. Evaluation verifies dataset and
artifact checksums and split settings before reporting results. The exact-feature
row audit found 0 duplicate rows overall and
0 held-out rows identical to training rows.

This audit does not establish independence between stars. Star identifiers are not
retained by the current downloader, so multiple candidates from the same star may
appear in both sets. Derived catalogue features and catalogue labels can reflect
shared processing or selection effects. Future validation should retain star IDs,
use grouped splits, investigate feature/label dependencies, and test an external dataset.

The model scores are uncalibrated. A score of 90% does not establish a 90% chance
that a planet exists. `make evaluate` produces a calibration plot, Brier score,
and log loss to help review score reliability; it does not fit a calibration model.
If calibration is added, fit it inside training folds, preserving the held-out set.

## Operation and maintenance

The UI requires five finite positive numbers and warns about inputs outside the
recorded dataset ranges. Such a warning is not a comprehensive out-of-distribution
detector. Some within-range combinations may still be physically implausible.

Retrain and review results when data, features, methodology, or dependencies change.
Keep model artifacts and metadata together. Never load untrusted joblib files.
See [deployment instructions](DEPLOYMENT.md) for updating and rolling back Render.

# Model card: Kepler catalogue classifier

## Intended use

An educational demonstration of supervised classification on NASA Kepler Objects
of Interest (KOI) catalogue features. It predicts which of two historical catalogue
classes the supplied measurements resemble. It cannot confirm a planet or replace
astronomical follow-up. It has not been validated for scientific discovery,
other telescopes, future surveys, or decisions about individual stars.

## Model and data

- Model version: `6b1d98c66e37` (first 12 characters of model SHA-256).
- Training time (UTC): `2026-11-04T17:26:29.961984+00:00`.
- Source: NASA Exoplanet Archive cumulative KOI table; confirmed and false-positive rows only.
- Label mapping: 1 = CONFIRMED; 0 = FALSE POSITIVE. Unlabelled candidates are excluded.
- Rows: 7,587 (2,748 confirmed; 4,839 false positive).
- Dataset SHA-256: `48c8bb380e05eb0796825fd715c8fd3b67a029d828c878b0fd412d4fc5286489`.
- Inputs: orbital period, transit duration, depth, planetary radius, equilibrium temperature.
- Method: training-median imputation, StandardScaler, 300-tree RandomForest, seed 42.
- Validation: fixed GroupShuffleSplit by kepid, 6,041 training and 1,546 held-out candidates.
- Stars: 5,312 training, 1,329 held out; zero overlap.
- kepid is retained for splitting and audits only; it is never a predictor feature.

Exact download URL, query, timestamp, data hash, code/source hashes, library versions,
model hashes, missing-value counts, and split settings are in
[`models/metadata.json`](../models/metadata.json). Training was run from a modified
working tree; its source hashes identify the actual training code. An unchanged
seed and data do not guarantee identical artifacts across library versions.

## Held-out results

| Metric | Result |
| --- | ---: |
| Accuracy | 88.36% |
| Majority-class baseline accuracy | 62.03% |
| ROC-AUC | 0.9497 |
| Confirmed-class precision | 82.77% |
| Confirmed-class recall | 87.56% |
| Brier score (lower is better; 0 is perfect) | 0.0845 |
| Log loss (lower is better) | 0.2935 |

| Actual class | Predicted false positive | Predicted confirmed |
| --- | ---: | ---: |
| False positive | 852 | 107 |
| Confirmed | 73 | 514 |

These are a single split's results, not confidence intervals. Tests on synthetic
fixtures validate the software, not these scientific performance claims.

The [saved evaluation report](evaluation.json) contains the machine-readable results.

![Reliability diagram for the uncalibrated model scores](calibration.png)

## Reliability and leakage review

Preprocessing is fitted on training data only. Evaluation verifies dataset and
artifact checksums and split settings before reporting results. The exact-feature
row audit found 0 duplicate rows overall and
0 held-out rows identical to training rows.

The new split uses kepid star IDs and has zero shared stars. A comparison on the
same data found 264 shared stars in the older candidate-random split. Accuracy
changes from 89.66% to 88.36%, with different held-out objects and class proportions.
This single comparison does not isolate the causal effect of leakage or establish
statistical significance. The seed, model settings and decision threshold were
fixed before inspecting the grouped holdout. See [the comparison](VALIDATION.md).

This audit does not rule out catalogue selection effects or feature/label
relationships introduced by shared catalogue processing. Grouping by star addresses
one leakage risk, not all of them. Independent survey validation and uncertainty
estimates remain future work. Do not tune settings using these holdout results.

The model scores are uncalibrated. A score of 90% does not establish a 90% chance
that a planet exists. `make evaluate` produces a calibration plot, Brier score,
and log loss to help review score reliability. A five-fold star-grouped sigmoid
calibrator was fitted and assessed using training data only. It improved log loss
but worsened Brier score, so the predeclared adoption rule retained raw scores.
See [calibration review](CALIBRATION.md) for the exact policy, metrics and leakage
checks. No calibration method was selected using the outer holdout.

## Operation and maintenance

The UI requires five finite positive numbers and warns about inputs outside the
recorded dataset ranges. Such a warning is not a comprehensive out-of-distribution
detector. Some within-range combinations may still be physically implausible.

Retrain and review results when data, features, methodology, or dependencies change.
Keep model artifacts and metadata together. Never load untrusted joblib files.
See [deployment instructions](DEPLOYMENT.md) for updating and rolling back Render.

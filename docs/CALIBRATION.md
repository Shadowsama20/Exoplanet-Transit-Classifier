# Probability calibration review

Calibration adjusts class scores so that predicted probabilities better match
observed class frequencies. It does not verify a planet or guarantee performance
on a different survey.

## Fixed method and selection rule

The candidate method was sigmoid calibration with five star-grouped folds,
`ensemble=False`. Each fold fits its own imputer, scaler and RandomForest inside
a pipeline. Out-of-fold training scores fit the calibrator, and the base pipeline
is then refitted on all supplied training rows. No star spans a fold boundary.

Before reporting the outer holdout, the method was assessed on a separate fixed
star-grouped split **inside the training set**: 4,249 fitting stars and
1,063 assessment stars. The predetermined adoption rule required
strictly lower Brier score and no higher log loss on those assessment stars. The
outer holdout was not passed to the selection function. Neither seeds, thresholds,
fold counts nor methods were searched to improve outer-test performance.

## Results

Lower is better for both probability error measures.

| Data | Measure | Raw | Sigmoid |
| --- | --- | ---: | ---: |
| Training-only assessment | Brier score | 0.08469 | 0.08774 |
| Training-only assessment | Log loss | 0.29786 | 0.28647 |
| Outer star holdout (reporting only) | Brier score | 0.08445 | 0.08600 |
| Outer star holdout (reporting only) | Log loss | 0.29350 | 0.28284 |
| Outer star holdout (reporting only) | Accuracy | 88.36% | 88.23% |

**Decision: retain raw scores.** Sigmoid improved log loss but worsened Brier
score, so it failed the predeclared training-only adoption rule. The reported
holdout results did not determine this decision. This is not evidence that
calibration never works; it is evidence that this candidate method did not pass
our chosen rule on this data.

The selected model still scores 88.4% accuracy on unseen stars. The app explicitly
labels raw scores as uncalibrated. Its catalogue-class scores must not be read as
the probability that a planet actually exists.

## Reproduction and audit

Run `make train evaluate` with the current star-ID dataset. Training records the
assessment positions, star overlap audit, fold settings, selection rule, both
assessment results, and outer comparison in `models/metadata.json`. Evaluation
copies the outer comparison to `results/metrics.json`. The saved preprocessor is
now an identity adapter; the actual preprocessing lives inside the model pipeline
so calibration folds cannot learn imputation or scaling from validation rows.

The feature importance chart describes the final base forest, not a separate
importance calculation for the calibration transformation. The calibration chart
shows the **selected** model; it does not imply calibration was adopted.

Tests verify that no outer-holdout row reaches any imputer fit, calibration folds
share no stars, probabilities sum to one, and selection follows the training-only
rule. See [raw evaluation](evaluation.json) and [model card](MODEL_CARD.md).

This holdout has been reported in earlier development and is not a new blind test.
Further model selection should use training-only resampling; a genuinely external
dataset is needed for a fresh scientific performance estimate.

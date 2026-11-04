# Validation on unseen stars

The five prediction inputs have not changed. The NASA download now also retains
`kepid`, the Kepler star identifier, for evaluation bookkeeping only.

## Fixed comparison

Both methods use the same 7,587 labelled candidates, five features,
training-only preprocessing, 300-tree RandomForest, and seed 42. No split or model
was selected based on the resulting test performance.

| Check | Candidate-random (old) | Star-grouped (new) |
| --- | ---: | ---: |
| Accuracy | 89.66% | 88.36% |
| ROC-AUC | 0.9575 | 0.9497 |
| Held-out candidates | 1,518 | 1,546 |
| Stars shared across train/test | 264 | 0 |

The new split trains on 6,041 candidates from 5,312 stars
and tests on 1,546 candidates from 1,329 different stars.
GroupShuffleSplit reserves 20% of stars. Candidate counts and class proportions
therefore need not match the old stratified 20%-of-candidates split.

Accuracy decreases by 1.30 percentage points.
The new result better matches the question of predicting candidates around unseen
stars. Different test objects and class proportions mean the entire decrease
cannot be attributed solely to shared-star leakage. This is one fixed holdout,
not a statistical confidence interval or external telescope validation.

## Reproduce

```bash
make fetch train evaluate compare
```

Old downloads without kepid must be refreshed. Missing, fractional, nonpositive,
or invalid IDs cause an error; there is no candidate-random fallback. Every
labelled candidate from a star stays on one side of the split. A split missing
either class fails explicitly instead of trying seeds until a favorable result appears.

Training stores holdout row positions, star counts and star-membership checksums
in metadata. Evaluation verifies the data checksum, model checksums, split method,
settings and reproduced membership before computing results.
`make compare` fits separate comparison models without changing the deployment bundle.

Raw results: [comparison](validation_comparison.json) and [grouped evaluation](evaluation.json).
The deployed bundle is trained using the star-grouped split. Test rows are never
used to fit imputation, scaling, or the forest. The app needs no star ID input.

Training-only calibration has now been evaluated; the sigmoid and isotonic methods
did not pass their adoption rule, so raw scores were retained. See [calibration review](CALIBRATION.md).
Future work includes external validation and confidence intervals. These checks do not prove that a new planet exists.

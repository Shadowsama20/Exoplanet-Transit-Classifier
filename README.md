# Kepler Exoplanet Transit Classifier

[![CI](https://github.com/Shadowsama20/Exoplanet-Transit-Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Shadowsama20/Exoplanet-Transit-Classifier/actions/workflows/ci.yml)

A machine learning pipeline that classifies Kepler transit candidates as
**CONFIRMED** planets (label 1) or **FALSE POSITIVES** (label 0) with a
RandomForest classifier.

**The model is trained on real NASA telescope data:** the cumulative Kepler
Objects of Interest (KOI) table from the NASA Exoplanet Archive. It was
evaluated using 7,587 labelled candidates from 6,641 stars. With entire stars
held out of training, it reaches **88.4% accuracy** and **ROC-AUC 0.950** on
1,546 candidates from 1,329 unseen stars. The older candidate-random split scored
89.7% accuracy but shared 264 stars between training and testing.

## Using the app for the first time

Start with the illustrative values already filled in and press **Classify**.
Each input explains its meaning, units and NASA column name. For real catalogue
data, copy all five measurements from one candidate row in the NASA KOI cumulative
table. Do not substitute zero or guessed numbers for missing measurements.
The result explains which catalogue class the measurements resemble; it cannot
confirm or rule out a planet.

## App preview

![Kepler classifier showing an illustrative prediction](docs/app-preview.png)

## Features

Each candidate is described by five features from the KOI table:

| Feature        | Description                        | Unit          |
|----------------|------------------------------------|---------------|
| `koi_period`   | Orbital period                     | days          |
| `koi_duration` | Transit duration                   | hours         |
| `koi_depth`    | Transit depth                      | ppm           |
| `koi_prad`     | Planetary radius                   | Earth radii   |
| `koi_teq`      | Equilibrium temperature            | K             |

Missing values (about 3% of rows for depth, radius and temperature) are filled
with the training-set median.

## Pipeline

```
scripts/fetch_nasa_kepler.py  ->  data/kepler_data.csv
                                  (NASA Exoplanet Archive KOI table, CONFIRMED / FALSE POSITIVE only)
src/data_loader.py            ->  load and validate; define median imputer + StandardScaler
src/train.py                  ->  hold out 20% of stars, fit imputer, scaler and
                                  RandomForest on training stars only, save to models/
src/evaluate.py               ->  test-set metrics, ROC curve, feature importance -> results/
app.py                        ->  Gradio web UI for single-candidate predictions
```

## Project layout

```
scripts/fetch_nasa_kepler.py      Downloads and cleans the real KOI data
scripts/generate_mock_kepler.py   Synthetic data generator (offline fallback)
src/data_loader.py                Loading, validation and preprocessor definition
src/train.py                      Training and evaluation metrics
src/evaluate.py                   Charts for the saved model
app.py                            Gradio interface
data/                             Dataset (git-ignored; folder kept via .gitkeep)
models/                           Tracked deployment model, preprocessor and metadata
results/                          Generated charts (git-ignored)
requirements.txt                  Python dependencies
```

## Setup

Requires Python 3.12 and an internet connection for the data download.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.lock
```

## Usage

Run these from the project root, in order:

```bash
# 1. Download the KOI table from the NASA Exoplanet Archive -> data/kepler_data.csv
python -m scripts.fetch_nasa_kepler

# 2. Train the model -> models/random_forest.joblib, models/preprocessor.joblib
python -m src.train

# 3. Evaluate on the test split -> results/roc_curve.png, results/feature_importance.png
python -m src.evaluate

# 4. Launch the web interface (http://127.0.0.1:7860)
python app.py
```

Run package commands with `python -m` from the project root so imports are consistent.

To inspect the raw feature, missing-value and label summary, run `python -m src.data_loader`.

### Offline fallback

`scripts/generate_mock_kepler.py` produces a synthetic dataset with the same
columns, including synthetic `kepid` star IDs. It writes to `data/mock_kepler_data.csv`, so it never touches the real
`data/kepler_data.csv`. The training and evaluation scripts still read the real
file; the mock file is only for experiments and tests.

## Method notes

- The imputer and scaler are fitted on the training split only, then applied to
  the test split. Fitting on the full dataset would leak test statistics.
- The split is seeded (`random_state=42`) and groups candidates by `kepid`.
  `GroupShuffleSplit` holds out 20% of distinct stars, not exactly 20% of rows;
  class proportions can differ between training and testing. Star IDs never enter the model.
- The RandomForest uses 300 trees. Feature importance is the mean decrease in impurity.
- Predictions in `app.py` are catalogue-class scores from the same model; they are not
  calibrated scientific claims about a specific star.

## License

Original project code is available under **MIT OR Apache-2.0**, at your choice.
See [LICENSE](LICENSE), [MIT](LICENSE-MIT), and [Apache 2.0](LICENSE-APACHE).
NASA data and third-party dependencies retain their own terms.

## Development standards

Python 3.12 is the supported runtime (`.python-version` and `pyproject.toml`).
`requirements.txt` pins direct runtime dependencies; `requirements.lock` pins the
full runtime environment. `requirements-dev.lock` adds pytest and Ruff with all
transitive versions pinned. Install the development lock for repeatable setup:

```bash
make setup
make test
make lint
make fetch       # requires NASA archive network access
make train
make evaluate
make app
```

On systems without Make, use `.venv/bin/python -m pip install -r requirements-dev.lock`,
`python -m pytest`, `python -m ruff check .`, and `python -m ruff format --check .`
after activating the virtual environment. `make format` applies formatting fixes.
For runtime-only installation use `pip install -r requirements.lock`.
To update dependencies deliberately, update direct pins, resolve in a clean Python
3.12 environment, regenerate both lock files, and run tests and lint before committing.
These version locks target Python 3.12; they do not include artifact hashes.

Offline tests use the committed synthetic fixture in `tests/fixtures/kepler.csv`.
They exercise schema validation, label mapping, training-only imputation, model
serialization, chart generation, and predictions. Generated test models and charts
stay in temporary directories. Test metrics are not scientific model benchmarks.
Live NASA access and real-data training are separate integration checks.

Shared paths, labels, features, and training settings live in `src/config.py`.
Training and download commands report progress through logging and return a nonzero
exit code on failure. Dataset errors identify missing files, invalid labels, or
unusable features. The UI loads artifacts on first prediction and validates numeric
inputs. The model and its metadata are cached together; restart the UI after retraining
to reload the complete bundle. Only load joblib
files produced by trusted sources.

In restricted cloud environments allow `exoplanetarchive.ipac.caltech.edu` for data
and PyPI package hosts for installation. If home cache directories are read-only,
set `MPLCONFIGDIR` and `XDG_CACHE_HOME` to writable directories. No API keys are needed.

## Continuous integration

The `CI` GitHub Actions workflow runs on pushes and pull requests, and can also be
started manually from the Actions tab. It installs `requirements-dev.lock` on
Python 3.12, checks dependency compatibility, and runs `make lint` and `make test`.
The tests use synthetic fixture data and temporary artifacts; CI does not download
NASA data. It also verifies a prediction using the committed deployment model and
metadata, so missing or incompatible release artifacts fail CI. No repository secrets
are required.

Real-data validation is a separate integration step. After enabling access to
`exoplanetarchive.ipac.caltech.edu`, run:

```bash
make fetch
make train
make evaluate
```

Inspect the download counts, held-out classification report and ROC-AUC, and the
charts in `results/`. Dataset contents can change, so the README's historical
metrics are a reference rather than an enforced passing threshold. A successful
CI run alone does not validate the current real-data model.

## Model reliability and tracking

This is an educational catalogue classifier, not a planet discovery or confirmation
system. A predicted CONFIRMED class means the inputs resemble that catalogue class;
it does not establish that a planet exists. Scores are uncalibrated. Catalogue
selection effects can inflate catalogue performance. Candidates from the same star
are now kept together, avoiding shared stars between training and testing. See the [model card](docs/MODEL_CARD.md) for results and limitations.

Each training run writes `models/metadata.json`: data checksum and source record,
training time, code revision and source hashes, dependency versions, model checksums,
feature ranges, split settings, and held-out metrics. The app verifies the checksums
before loading artifacts. Retrain to migrate older artifacts without metadata.

Evaluation rejects changed data or mismatched artifacts. It writes `results/metrics.json`
with class metrics, confusion matrix, Brier score, log loss, majority-class baseline,
a duplicate-row audit, and the raw/sigmoid/isotonic calibration comparison. `results/calibration.png` visualizes score reliability;
it displays the selected model. Training now evaluates five-fold sigmoid and isotonic calibration
using a training-only assessment split; it is adopted only if Brier score improves
without worsening log loss. Both candidates failed that rule on the current data, so scores remain
uncalibrated. See [calibration review](docs/CALIBRATION.md).
Star-grouped validation is implemented; independent
external validation and uncertainty estimates remain future work.

Run `make fetch train evaluate compare` to reproduce the grouped evaluation and
compare it with the old candidate-random method on the same data. Existing CSVs
without `kepid` must be downloaded again; training fails rather than silently
falling back to a random split. Evaluation verifies the stored holdout row positions
and star membership hashes. See [split comparison](docs/VALIDATION.md).

See [Render deployment](docs/DEPLOYMENT.md) and [contribution guidance](CONTRIBUTING.md).

Calibration preprocessing is fitted inside each star-grouped fold. The separate
preprocessor artifact is an identity adapter; the model file contains the full
preprocessing pipeline. Keep both files and metadata together when deploying.

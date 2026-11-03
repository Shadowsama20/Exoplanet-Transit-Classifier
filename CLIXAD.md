# Agent guidance

Use the existing checkout; tasks are isolated. Preserve user changes.
Python 3.12 is supported. Run `make setup`, `make test`, and `make lint`.
Use `python -m src.train`, `python -m src.evaluate`, and
`python -m scripts.fetch_nasa_kepler` from the repository root.
Shared configuration is in src/config.py. Keep imputation and scaling fitted on
the training split only. Label 1 means CONFIRMED; 0 means FALSE POSITIVE.
Offline tests use a synthetic fixture and temporary artifacts. Never replace the
real data/kepler_data.csv with mock data. NASA fetch is an online integration step.
Keep dependency pins and lock files synchronized when updating dependencies.
Do not commit virtual environments, datasets, trained models, or evaluation outputs.
See README.md for full setup, validation, and runtime instructions.

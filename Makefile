PYTHON ?= .venv/bin/python

.PHONY: setup fetch train evaluate app test lint format compare
setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements-dev.lock
fetch:
	$(PYTHON) -m scripts.fetch_nasa_kepler
train:
	$(PYTHON) -m src.train
compare:
	$(PYTHON) -m src.compare_validation
evaluate:
	$(PYTHON) -m src.evaluate
app:
	$(PYTHON) app.py
test:
	$(PYTHON) -m pytest
lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

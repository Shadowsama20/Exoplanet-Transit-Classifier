# Contributing

Use Python 3.12. Create a virtual environment and install `requirements-dev.lock`,
or run `make setup`. Before opening a pull request run `make test lint`.

CI also runs a separate Pipeguard leakage check on `src/train.py` using the
project's grouped split helper. To reproduce it, use a separate Python 3.12
virtual environment (activate it first) and run from the repository root:

```sh
python -m pip install --no-deps "pipeguard-ml @ git+https://github.com/Shadowsama20/pipeguard-ml.git@704c71108f70dd09a71789d35f2b11df1ba3c125"
pipeguard --index-split src.splitting.group_split src/train.py
python -m unittest -v scripts.check_pipeguard
```

Keep the Pipeguard commit pin in sync with `.github/workflows/ci.yml` when
updating it. The scan is static, does not train a model, and complements (rather
than replaces) the existing star-disjoint and calibration tests. Pipeguard does
not prove the absence of leakage across arbitrary helper calls.

Keep changes focused and describe what changed, why, and how it was checked.
Include a regression test for a bug fix. Offline tests must use temporary outputs
and synthetic fixtures; they must not require NASA access or overwrite the saved model.
Do not commit downloaded datasets, secrets, virtual environments, or generated charts.
The tracked deployment model files and `models/metadata.json` are an intentional
exception: update them together only after real-data training and evaluation.

When changing dependencies, update direct pins and resolve the lock files in a
clean Python 3.12 environment. Do not modify a test split or threshold merely to
improve reported results. Keep training-only preprocessing and document any change
to the validation method in the model card.

Contributions to original project code are offered under MIT OR Apache-2.0.

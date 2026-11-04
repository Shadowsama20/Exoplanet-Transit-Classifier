# Deploying on Render

The service uses Python 3.12, a Gradio web server, and a model trained before deployment.
It does not download NASA data or retrain each time someone opens the app.

## Existing service

In Render, open the connected web service and check:

- Branch: `main`.
- Python version: `3.12.14` (set `PYTHON_VERSION` under Environment).
- Build command: `pip install -r requirements.lock && python -c "from app import load_artifacts; load_artifacts()"`.
- Start command: `python app.py`.
- Environment: `GRADIO_ANALYTICS_ENABLED=False`.
- Health check path: `/`.

Render supplies `PORT`; the app binds to it on `0.0.0.0`. No API keys are needed.
The build check verifies the model, preprocessor, and metadata match, including the internal preprocessing pipeline. Only load
trusted joblib files: these files can execute code when loaded.

`render.yaml` provides the same settings for a new Blueprint service. Adding that
file does not automatically reconfigure an existing manually created service.
Apply settings to the existing service rather than accidentally creating a second one.

## Updating the model

1. In the development environment, run `make fetch train evaluate compare`. The dataset must include `kepid` star IDs;
   these are used only for splitting and do not change the app inputs.
2. Inspect `results/metrics.json` and the ROC, calibration, and feature importance charts.
3. Update the model card if metrics or methodology change. Run `make test lint`.
4. Commit both tracked joblib files and `models/metadata.json` together; push to GitHub.
5. Deploy the intended commit in Render. Verify its commit ID in the deployment details.
6. Open the live app, classify an example, and check the logs for errors.

Restart the app after updating artifacts: the process caches its model. Files generated
on Render should not be treated as durable storage. If a deployment fails, use Render's
rollback controls to restore the previous successful deployment, including its model.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Model details missing or checksums differ | Commit matching model files and metadata from one training run. |
| Dependency or model version error | Check Python 3.12 and install the complete runtime lock. |
| NASA HTTP 403 during development | Allow the NASA archive domain in the development environment. Deployment itself needs no NASA connection. |
| App works locally but Render fails | Check the deployed commit, build command, port binding, and Render logs. |

The `/` health check confirms the UI responds. A real prediction after deployment
is still necessary to verify the model path and prediction behavior.

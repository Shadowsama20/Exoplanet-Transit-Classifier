"""Gradio web interface for the Kepler transit classifier.

Loads models/random_forest.joblib and models/preprocessor.joblib (produced by
src/train.py) and predicts CONFIRMED vs FALSE POSITIVE for one candidate.

Usage (from the project root):
    python app.py
"""

import json
import logging
import math
import os
import platform
from functools import lru_cache
from importlib.metadata import version

import gradio as gr
import joblib
import pandas as pd

from src.config import LABELS, METADATA_PATH, MODEL_PATH, PREPROCESSOR_PATH
from src.data_loader import FEATURE_COLUMNS
from src.reporting import sha256

# Input ranges and defaults per feature: (label, min, max, step, default, unit).
FEATURE_SPECS = {
    "koi_period": ("Orbital period", 0.0, 1100.0, 0.1, 10.0, "days"),
    "koi_duration": ("Transit duration", 0.0, 140.0, 0.1, 3.0, "hours"),
    "koi_depth": ("Transit depth", 0.0, 1500000.0, 1.0, 500.0, "ppm"),
    "koi_prad": ("Planetary radius", 0.0, 200000.0, 0.1, 2.3, "Earth radii"),
    "koi_teq": ("Equilibrium temperature", 0.0, 15000.0, 1.0, 800.0, "K"),
}


class PredictionInputError(ValueError):
    """A visitor supplied an invalid input."""


@lru_cache(maxsize=1)
def load_artifacts():
    """Load trusted local artifacts on first prediction, not module import."""
    for path in (MODEL_PATH, PREPROCESSOR_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run python -m src.train first.")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "Model details are missing. Train the model before starting the app."
        )
    metadata = json.loads(METADATA_PATH.read_text())
    if metadata["artifacts"]["model_sha256"] != sha256(MODEL_PATH) or metadata["artifacts"][
        "preprocessor_sha256"
    ] != sha256(PREPROCESSOR_PATH):
        raise ValueError("Model files and details do not match. Retrain the model.")
    if platform.python_version_tuple()[:2] != tuple(metadata["python"].split(".")[:2]):
        raise RuntimeError("Use the Python version documented in .python-version.")
    for package, expected in metadata["packages"].items():
        if version(package) != expected:
            raise RuntimeError(
                f"{package} version differs from training. Install requirements.lock."
            )
    return joblib.load(MODEL_PATH), joblib.load(PREPROCESSOR_PATH), metadata


def predict(*values: float) -> tuple[str, dict[str, float]]:
    """Return the predicted class and per-class probabilities for one candidate."""
    if len(values) != len(FEATURE_COLUMNS):
        raise PredictionInputError("Provide exactly five transit features.")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values):
        raise PredictionInputError("Transit features must be finite, positive numbers.")
    model, preprocessor, _ = load_artifacts()
    row = pd.DataFrame([dict(zip(FEATURE_COLUMNS, values))], columns=FEATURE_COLUMNS)
    X = preprocessor.transform(row)
    proba = model.predict_proba(X)[0]

    # Map model.classes_ to labels so the output does not depend on column order.
    probs = {LABELS[int(c)]: float(p) for c, p in zip(model.classes_, proba)}
    prediction = max(probs, key=probs.get)
    return prediction, probs


def predict_for_ui(*values):
    """Display helpful errors without exposing server paths to visitors."""
    try:
        prediction, probabilities = predict(*values)
        _, _, metadata = load_artifacts()
        outside = [
            FEATURE_SPECS[c][0]
            for c, v in zip(FEATURE_COLUMNS, values)
            if not metadata["feature_ranges"][c]["min"] <= v <= metadata["feature_ranges"][c]["max"]
        ]
        if metadata["training"].get("calibration", {}).get("selected_method", "none") != "none":
            status = " Scores use calibration fitted on training stars."
        else:
            status = " Scores are uncalibrated."
        message = (
            f"Model {metadata['model_version']} · This is a model suggestion, not confirmation of a planet."
            + status
        )
        if outside:
            message += (
                " Outside the training range: " + ", ".join(outside) + ". Interpret cautiously."
            )
        return "Predicted catalogue class: " + prediction, probabilities, message
    except PredictionInputError as exc:
        raise gr.Error(
            "Enter a positive number in every field. If the issue persists, contact the app owner."
        ) from exc
    except Exception as exc:
        logging.exception("Prediction failed")
        raise gr.Error("The model is temporarily unavailable. Please try again later.") from exc


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Kepler Transit Classifier") as demo:
        gr.Markdown(
            "# Kepler Transit Classifier\n"
            "Enter the five transit features for one candidate. The model predicts "
            "which catalogue class the candidate resembles: **CONFIRMED** or **FALSE POSITIVE**. "
            "This educational tool cannot confirm a new planet. Scores are estimates of catalogue classes, not "
            "probabilities that a planet exists."
        )

        inputs = []
        with gr.Row():
            for col in FEATURE_COLUMNS:
                label, lo, hi, step, default, unit = FEATURE_SPECS[col]
                with gr.Column():
                    slider = gr.Slider(
                        minimum=lo,
                        maximum=hi,
                        step=step,
                        value=default,
                        label=f"{label} ({unit})",
                    )
                    number = gr.Number(value=default, label=f"{label} ({unit}) – exact value")
                    # Keep slider and number box in sync; .input fires only on user edits,
                    # which avoids feedback loops.
                    slider.input(lambda v: v, inputs=slider, outputs=number)
                    number.input(
                        lambda v, lo=lo, hi=hi: min(max(v, lo), hi) if v is not None else lo,
                        inputs=number,
                        outputs=slider,
                    )
                    inputs.append(number)

        with gr.Row():
            predict_button = gr.Button("Classify", variant="primary")
        with gr.Row():
            prediction_box = gr.Textbox(label="Prediction", interactive=False)
            confidence = gr.Label(label="Catalogue-class scores", num_top_classes=2)

        explanation = gr.Markdown()
        gr.Examples(
            examples=[[10, 3, 500, 2.3, 800], [2, 5, 50000, 30, 1600]],
            inputs=inputs,
            label="Example inputs (illustrative, not verified objects)",
        )
        predict_button.click(
            fn=predict_for_ui,
            inputs=inputs,
            outputs=[prediction_box, confidence, explanation],
            api_name="predict",
        )

    return demo


if __name__ == "__main__":
    # Create the interface instance before launching
    demo = build_interface()
    # Binds to 0.0.0.0 to allow external web traffic
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))

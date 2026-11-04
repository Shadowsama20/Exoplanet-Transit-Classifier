"""Shared paths, feature schema, and reproducible training settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "kepler_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = MODELS_DIR / "random_forest.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
FEATURE_COLUMNS = ["koi_period", "koi_duration", "koi_depth", "koi_prad", "koi_teq"]
TARGET_COLUMN = "label"
LABELS = {1: "CONFIRMED", 0: "FALSE POSITIVE"}
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 300

METADATA_PATH = MODELS_DIR / "metadata.json"

GROUP_COLUMN = "kepid"
SPLIT_METHOD = "group_shuffle_by_kepid"

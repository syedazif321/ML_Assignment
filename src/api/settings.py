"""
API settings. Paths come from the project config (resolved from this file's
location, not the working directory). MODEL_DIR can be overridden with an
environment variable, e.g. on a host that stores models elsewhere.
"""

import os
from pathlib import Path

from config import MODELS_DIR

API_TITLE = "Lung cancer subtype classifier (ADENO vs SQUAMOUS)"
API_VERSION = "1.0.0"

MODEL_DIR = Path(os.environ.get("MODEL_DIR", MODELS_DIR)).resolve()

# key used in ?model=...  ->  files written by Stage 7 (src/run_final_evaluation.py)
MODEL_FILES = {
    "logistic_regression": "final_logistic_regression",
    "random_forest": "final_random_forest",
}
PRIMARY_MODEL_KEY = "logistic_regression"

# Accepted age range: the Stage 3 cleaning rule treats ages outside 0-120 as invalid.
AGE_MIN, AGE_MAX = 0, 120
# Ages present in the 311 training slides (data/processed/X.csv, Stage 3). Outside this
# range the model is extrapolating, so the response carries a warning.
TRAINING_AGE_MIN, TRAINING_AGE_MAX = 29, 85

SHORT_DISCLAIMER = "Research and educational prototype only. Not clinically validated."
DISCLAIMER = (
    "This is an educational and research prototype developed using a small, single-source "
    "dataset. It has not undergone external validation and is not intended for clinical "
    "diagnosis or medical decision-making."
)

NO_MARKER_WARNING = (
    "No IHC marker results were provided. Predictions in this situation were substantially "
    "less reliable during evaluation. Interpret with caution."
)

# Stage 7 test-set results (reports/final_evaluation/), shown by /model-info.
EVALUATION_SUMMARY = {
    "test_slides": 61,
    "logistic_regression_test_balanced_accuracy": 0.776,
    "logistic_regression_test_roc_auc": 0.865,
    "correct_with_at_least_one_marker": "29 / 30",
    "correct_with_no_markers": "15 / 31",
    "note": "Single held-out split of one dataset; no external validation.",
}

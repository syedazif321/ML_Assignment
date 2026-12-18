"""Project-wide constants: paths, dataset facts verified in Stage 1, random seed."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "IPD_LUNG 2.csv"
CSV_ENCODING = "cp1252"  # Stage 1: the file is not valid UTF-8 (byte 0x96 = en-dash)

# One seed for every random operation in the project (plot jitter now; splits later).
RANDOM_SEED = 42

TARGET = "label"
CLASSES = ["ADENO", "SQUAMOUS"]
MARKER_COLUMNS = ["CK7", "CK20", "TTF1", "Napsin A", "p40"]

REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_FIGURES_DIR = REPORTS_DIR / "figures" / "eda"
EDA_REPORT_PATH = REPORTS_DIR / "eda" / "eda_report.txt"

# ---------------------------------------------------------------- Stage 3
POSITIVE_CLASS = "SQUAMOUS"          # encoded as 1 (minority class, see imbalance plan)
GROUP_COLUMN = "case_id"             # kept aside for group-based splitting later

# Markers used as features (post-IHC scenario). CK7/CK20 are excluded from the
# primary feature set: only 29 / 22 of 311 slides were tested (Stage 2 EDA).
PRIMARY_MARKERS = ["TTF1", "Napsin A", "p40"]
EXCLUDED_SPARSE_MARKERS = ["CK7", "CK20"]

# Marker corrections APPROVED by the project owner (Stage 3 decision 1):
# the 9 rows whose IHC text was never transferred to the marker columns, and the
# 2 suspected entry errors. Only primary markers (TTF1, Napsin A, p40) are corrected,
# and only where the IHC text gives a clear result (positive/negative), or where the
# report demonstrably does not mention the marker (value -> not_tested).
# Every other audit item stays "proposed, not applied".
APPROVED_MARKER_CORRECTION_SLIDES = [
    # untransferred: IHC text present, all marker columns empty
    "IN Lungs-0159", "IN Lungs-0263",          # text has only ALK/PDL1 -> nothing to transfer
    "IN Lungs-0552", "IN Lungs-0610", "IN Lungs-0611", "IN Lungs-0612",
    "IN Lungs-0613", "IN Lungs-0619", "IN Lungs-0621",
    # suspected entry errors
    "IN Lungs-0149", "IN Lungs-0321",
]
APPLIED_CORRECTION_CATEGORIES = ["untransferred", "conflict", "unsupported"]  # never "text_equivocal"

# Row IN Lungs-0594 has SITE/LOCATION and IHC swapped. Not yet approved, so its
# site features are set to unknown instead of being read from marker text.
APPROVE_SITE_IHC_SWAP = False

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PREPROCESSING_REPORT_DIR = REPORTS_DIR / "preprocessing"

# ---------------------------------------------------------------- Stage 4
# Target proportions. Groups (case_id) are never split, so actual sizes differ slightly.
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.15
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
SPLIT_ASSIGNMENTS_PATH = SPLITS_DIR / "split_assignments.csv"
SPLITS_REPORT_DIR = REPORTS_DIR / "splitting"

# ---------------------------------------------------------------- Stage 5
CV_N_SPLITS = 5
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
MODEL_DEV_DIR = REPORTS_DIR / "model_development"

# ---------------------------------------------------------------- Stage 6
TUNING_DIR = REPORTS_DIR / "tuning"
TUNED_CONFIG_PATH = TUNING_DIR / "best_hyperparameters.json"
INNER_CV_N_SPLITS = 4   # nested CV: tuning folds inside each outer training part

# ---------------------------------------------------------------- Stage 7
# Chosen BEFORE the test set was opened (Stage 6 decision). Not to be changed by test results.
PRIMARY_MODEL = "Logistic Regression"
SECONDARY_MODEL = "Random Forest"
MODELS_DIR = PROJECT_ROOT / "models"
FINAL_EVAL_DIR = REPORTS_DIR / "final_evaluation"
BOOTSTRAP_ROUNDS = 2000

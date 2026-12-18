"""
Final evaluation building blocks: train the selected models on all development data,
save them, score them on the test set, and analyse the errors.
"""

import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import classification_report, confusion_matrix

from config import PROCESSED_DIR, RANDOM_SEED, TUNED_CONFIG_PATH
from model_development import compute_metrics, positive_scores
from preprocessing import ALL_FEATURES
from tuning import load_tuned_pipeline

CLASS_NAMES = ["ADENO", "SQUAMOUS"]   # 0, 1


def model_slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")


def train_final_model(name: str, X_dev: pd.DataFrame, y_dev: pd.Series):
    """
    The exact tuned configuration (read from best_hyperparameters.json),
    preprocessing + model fitted on the 250 development slides only.
    """
    pipeline = load_tuned_pipeline(name, TUNED_CONFIG_PATH, RANDOM_SEED)
    return pipeline.fit(X_dev, y_dev)


def file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_metadata(name: str, role: str, pipeline, X_dev: pd.DataFrame, y_dev: pd.Series) -> dict:
    saved = json.loads(TUNED_CONFIG_PATH.read_text())["models"][name]
    return {
        "model": name,
        "role": role,
        "hyperparameters": saved,
        "random_seed": RANDOM_SEED,
        "trained_on": "train + validation (grouped split), test set excluded",
        "n_training_samples": int(len(X_dev)),
        "n_training_squamous": int(y_dev.sum()),
        "input_features": ALL_FEATURES,
        "encoded_features": list(pipeline.named_steps["preprocess"].get_feature_names_out()),
        "classes": {"0": "ADENO", "1": "SQUAMOUS"},
        "positive_class": "SQUAMOUS",
        "decision_threshold": 0.5,
        "training_data_sha256": {f: file_sha256(PROCESSED_DIR / f)
                                 for f in ["X.csv", "y.csv", "groups.csv"]},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__,
                     "joblib": joblib.__version__},
        "intended_use": "Educational / research prototype. Not clinically validated.",
    }


def predict_frame(pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """One row per slide: truth, prediction, P(SQUAMOUS), and whether it is an error."""
    pred = pipeline.predict(X)
    proba = positive_scores(pipeline, X)
    df = pd.DataFrame({"y_true": y.values, "y_pred": pred, "p_squamous": proba}, index=X.index)
    df["true_label"] = df["y_true"].map(dict(enumerate(CLASS_NAMES)))
    df["predicted_label"] = df["y_pred"].map(dict(enumerate(CLASS_NAMES)))
    df["outcome"] = np.select(
        [(df.y_true == 1) & (df.y_pred == 1), (df.y_true == 0) & (df.y_pred == 0),
         (df.y_true == 1) & (df.y_pred == 0), (df.y_true == 0) & (df.y_pred == 1)],
        ["TP (squamous caught)", "TN (adeno correct)",
         "FN (squamous missed)", "FP (adeno called squamous)"], default="")
    return df


def test_metrics(pred: pd.DataFrame) -> dict:
    return compute_metrics(pred["y_true"], pred["y_pred"], pred["p_squamous"])


def confusion(pred: pd.DataFrame) -> np.ndarray:
    return confusion_matrix(pred["y_true"], pred["y_pred"], labels=[0, 1])


def report_text(pred: pd.DataFrame) -> str:
    return classification_report(pred["y_true"], pred["y_pred"], labels=[0, 1],
                                 target_names=CLASS_NAMES, digits=3, zero_division=0)


def bootstrap_ci(pred: pd.DataFrame, metrics: list[str], rounds: int, seed: int,
                 level: float = 0.95) -> pd.DataFrame:
    """
    Percentile bootstrap: resample the test slides with replacement `rounds` times
    and recompute each metric. Shows how much a 61-slide score could move.
    (Each test case has one slide, so resampling slides = resampling patients.)
    """
    rng = np.random.default_rng(seed)
    n = len(pred)
    y, yp, s = pred["y_true"].to_numpy(), pred["y_pred"].to_numpy(), pred["p_squamous"].to_numpy()
    draws = []
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:      # need both classes for recall / AUC
            continue
        draws.append(compute_metrics(y[idx], yp[idx], s[idx]))
    draws = pd.DataFrame(draws)[metrics]
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return pd.DataFrame({"ci_low": draws.quantile(lo), "ci_high": draws.quantile(hi)})


def error_rate_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Errors per category: how many slides, how many wrong."""
    g = frame.groupby(column, observed=True)
    out = pd.DataFrame({"slides": g.size(), "errors": g["is_error"].sum()})
    out["error_rate_%"] = (out["errors"] / out["slides"] * 100).round(1)
    return out

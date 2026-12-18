"""
Model development building blocks: the seven algorithms, the cross-validation folds,
the metrics, and the cross-validation loop.

Every model is wrapped in make_model_pipeline(), so the preprocessing
(imputer, scaler, one-hot encoder) is re-fitted from scratch inside each
training fold and never sees the validation fold.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from preprocessing import make_model_pipeline

BASELINE_NAME = "Baseline (always ADENO)"
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc",
           "adeno_recall", "squamous_recall"]


def get_models(seed: int) -> dict:
    """
    The seven algorithms with (near-)default settings. No tuning here: that is a
    later stage. class_weight="balanced" where the algorithm supports it.
    """
    return {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000,
                                                  random_state=seed),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=seed),
        "SVM (RBF kernel)": SVC(kernel="rbf", class_weight="balanced", random_state=seed),
        "K-Nearest Neighbors": KNeighborsClassifier(),             # no class_weight option
        "Gaussian Naive Bayes": GaussianNB(),                      # uses class priors instead
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),  # no class_weight
    }


def get_baseline() -> DummyClassifier:
    """Reference point, not a real model: always predicts the majority class."""
    return DummyClassifier(strategy="most_frequent")


def uses_class_weight(model) -> bool:
    return model.get_params().get("class_weight") == "balanced"


def make_cv_folds(y: pd.Series, groups: pd.Series, n_splits: int, seed: int
                  ) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Compute the folds ONCE, as a list of (train positions, validation positions),
    so every algorithm is trained and scored on exactly the same rows.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def positive_scores(fitted_pipeline, X: pd.DataFrame) -> np.ndarray:
    """
    A continuous "how squamous is this?" score for ROC-AUC.
    Probabilities when the model has them; SVC (without probability=True) gives a
    decision_function distance instead, and ROC-AUC only needs the ranking.
    """
    if hasattr(fitted_pipeline, "predict_proba"):
        return fitted_pipeline.predict_proba(X)[:, 1]
    return fitted_pipeline.decision_function(X)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    """All metrics with SQUAMOUS (1) as the positive class."""
    y_true = np.asarray(y_true)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if len(set(y_true)) == 2 else np.nan,
        "adeno_recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "squamous_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def fit_on_fold(model, X: pd.DataFrame, y: pd.Series, train_idx: np.ndarray):
    """A fresh, unfitted pipeline (clone) fitted on the training rows of one fold only."""
    pipeline = make_model_pipeline(clone(model))
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
    return pipeline


def cross_validate_model(name: str, model, X: pd.DataFrame, y: pd.Series, folds
                         ) -> tuple[list[dict], pd.DataFrame]:
    """
    Returns
      fold_rows    one dict per (fold, train/validation) with every metric
      predictions  out-of-fold predictions: each slide predicted once, by the
                   model that did NOT train on it
    """
    fold_rows, preds = [], []
    for fold, (tr, va) in enumerate(folds, start=1):
        pipeline = fit_on_fold(model, X, y, tr)
        for part, idx in (("train", tr), ("validation", va)):
            Xp, yp = X.iloc[idx], y.iloc[idx]
            y_pred = pipeline.predict(Xp)
            scores = positive_scores(pipeline, Xp)
            fold_rows.append({"model": name, "fold": fold, "set": part, "n": len(idx),
                              "n_squamous": int(yp.sum()),
                              **compute_metrics(yp, y_pred, scores)})
            if part == "validation":
                preds.append(pd.DataFrame({"model": name, "fold": fold, "y_true": yp.values,
                                           "y_pred": y_pred, "score": scores}, index=Xp.index))
    return fold_rows, pd.concat(preds)


def confusion_counts(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"ADENO->ADENO": tn, "ADENO->SQUAMOUS": fp,
            "SQUAMOUS->ADENO": fn, "SQUAMOUS->SQUAMOUS": tp}

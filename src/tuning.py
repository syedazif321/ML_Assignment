"""
Stage 6 building blocks: search spaces, the selection rule, and nested CV.

Every candidate is a full Pipeline (Stage 3 preprocessing + model), so the
imputer / scaler / encoder are re-fitted inside every training fold.
"""

import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted

from model_development import compute_metrics, make_cv_folds, positive_scores
from preprocessing import make_model_pipeline

TUNED_MODELS = ["Logistic Regression", "SVM (RBF kernel)", "Random Forest", "Gradient Boosting"]
PRIMARY = "balanced_accuracy"

# Scorers. SQUAMOUS (1) is the positive class.
SCORING = {
    "balanced_accuracy": "balanced_accuracy",
    "squamous_recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "adeno_recall": make_scorer(recall_score, pos_label=0, zero_division=0),
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    "roc_auc": "roc_auc",   # uses predict_proba, or decision_function for SVC
}


class SampleWeightedClassifier(ClassifierMixin, BaseEstimator):
    """
    Adds class balancing to a model that has no class_weight option
    (here: GradientBoostingClassifier).

    The weights are computed inside fit() from the y it is given, so in
    cross-validation they come from the training fold only:
        "balanced": weight = n_samples / (2 * n_samples_of_that_class)
        None      : every sample weight 1 (the normal model)
    """

    def __init__(self, estimator=None, class_weight=None):
        self.estimator = estimator
        self.class_weight = class_weight

    def fit(self, X, y):
        weights = (compute_sample_weight(self.class_weight, y)
                   if self.class_weight is not None else None)
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=weights)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        check_is_fitted(self)
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self)
        return self.estimator_.predict_proba(X)


def get_tuning_candidates(seed: int) -> dict:
    """
    model name -> (base estimator, parameter grid).
    Grid keys use the Pipeline step name "model__".
    """
    return {
        "Logistic Regression": (
            # saga supports both l1 and l2 penalties
            LogisticRegression(class_weight="balanced", solver="saga", max_iter=10000,
                               random_state=seed),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
             "model__penalty": ["l1", "l2"]},
        ),
        "SVM (RBF kernel)": (
            SVC(kernel="rbf", class_weight="balanced", random_state=seed),
            {"model__C": [0.1, 0.3, 1, 3, 10, 30],
             "model__gamma": ["scale", 0.01, 0.03, 0.1, 0.3]},
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=seed),
            {"model__n_estimators": [100, 300],
             "model__max_depth": [3, 5, None],
             "model__min_samples_split": [2, 10],
             "model__min_samples_leaf": [1, 3, 5],
             "model__max_features": ["sqrt", 0.5]},
        ),
        "Gradient Boosting": (
            SampleWeightedClassifier(GradientBoostingClassifier(random_state=seed)),
            {"model__class_weight": [None, "balanced"],
             "model__estimator__n_estimators": [50, 100, 200],
             "model__estimator__learning_rate": [0.03, 0.1],
             "model__estimator__max_depth": [1, 2, 3],
             "model__estimator__min_samples_leaf": [1, 5, 10]},
        ),
    }


def grid_size(grid: dict) -> int:
    return int(np.prod([len(v) for v in grid.values()]))


def run_grid_search(estimator, grid: dict, X, y, folds, n_jobs: int = -1) -> pd.DataFrame:
    """
    Cross-validate every combination on the given folds (no refit on all data).
    Returns sklearn's cv_results_ as a DataFrame, with train scores for the overfitting gap.
    """
    search = GridSearchCV(make_model_pipeline(estimator), grid, scoring=SCORING,
                          cv=folds, refit=False, return_train_score=True,
                          n_jobs=n_jobs, error_score="raise")
    search.fit(X, y)
    return pd.DataFrame(search.cv_results_)


def select_config(results: pd.DataFrame, n_folds: int) -> tuple[int, pd.DataFrame]:
    """
    Selection rule (avoids choosing on a tiny difference):
      1. pool = configurations whose mean balanced accuracy is within one
         standard error (std / sqrt(n_folds)) of the best configuration
      2. inside the pool: highest mean F1, then highest mean SQUAMOUS recall,
         then highest mean balanced accuracy
    Returns (row position of the chosen configuration, the pool).
    """
    m, s = f"mean_test_{PRIMARY}", f"std_test_{PRIMARY}"
    best = results[m].idxmax()
    threshold = results.loc[best, m] - results.loc[best, s] / np.sqrt(n_folds)
    pool = results[results[m] >= threshold - 1e-12]
    chosen = pool.sort_values(["mean_test_f1", "mean_test_squamous_recall", m],
                              ascending=False).index[0]
    return chosen, pool


def params_of(results: pd.DataFrame, row) -> dict:
    return dict(results.loc[row, "params"])


def build_pipeline(estimator, params: dict):
    """Unfitted pipeline with the chosen hyperparameters."""
    pipeline = make_model_pipeline(clone(estimator))
    pipeline.set_params(**params)
    return pipeline


def fold_table(results: pd.DataFrame, row, n_folds: int) -> pd.DataFrame:
    """Per-fold scores of one configuration (train and validation part of every fold)."""
    out = []
    for k in range(n_folds):
        for part, prefix in (("validation", "test"), ("train", "train")):
            out.append({"fold": k + 1, "set": part,
                        **{metric: results.loc[row, f"split{k}_{prefix}_{metric}"]
                           for metric in SCORING}})
    return pd.DataFrame(out)


def nested_cv(estimator, grid: dict, X, y, groups, outer_folds, inner_splits: int,
              seed: int) -> pd.DataFrame:
    """
    Honest estimate of "tuning + training":
      for each outer fold: tune on the outer-training part only (its own grouped,
      stratified inner folds), refit the chosen configuration on that part, then
      score once on the outer-validation part, which took no part in the choice.
    """
    rows = []
    for k, (tr, va) in enumerate(outer_folds, start=1):
        X_tr, y_tr, g_tr = X.iloc[tr], y.iloc[tr], groups.iloc[tr]
        inner = make_cv_folds(y_tr, g_tr, inner_splits, seed)
        results = run_grid_search(estimator, grid, X_tr, y_tr, inner)
        chosen, _ = select_config(results, inner_splits)
        params = params_of(results, chosen)
        pipeline = build_pipeline(estimator, params).fit(X_tr, y_tr)
        X_va, y_va = X.iloc[va], y.iloc[va]
        rows.append({"fold": k, **compute_metrics(y_va, pipeline.predict(X_va),
                                                  positive_scores(pipeline, X_va)),
                     "chosen_params": json.dumps(short_params(params))})
    return pd.DataFrame(rows)


def short_params(params: dict) -> dict:
    """'model__estimator__max_depth' -> 'max_depth' (for readable tables)."""
    return {k.split("__")[-1]: v for k, v in params.items()}


def save_configs(configs: dict, path, seed: int) -> None:
    """configs: model name -> full grid params. Saved with the seed so they can be rebuilt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"random_seed": seed, "models": configs}, indent=2))


def load_tuned_pipeline(name: str, path, seed: int):
    """Rebuild an UNFITTED tuned pipeline from the saved JSON (used by the final evaluation)."""
    saved = json.loads(path.read_text())
    estimator, _ = get_tuning_candidates(seed)[name]
    return build_pipeline(estimator, saved["models"][name])


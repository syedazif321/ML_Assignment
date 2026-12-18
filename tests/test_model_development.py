"""
Tests for Stage 5 model development.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests -q
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from config import CV_N_SPLITS, MODEL_COMPARISON_PATH, RANDOM_SEED
from data_loading import load_development_data, load_split_assignments
from model_development import (BASELINE_NAME, compute_metrics, fit_on_fold, get_models,
                               make_cv_folds, uses_class_weight)
from preprocessing import make_model_pipeline


@pytest.fixture(scope="module")
def dev():
    X, y, groups = load_development_data()
    folds = make_cv_folds(y, groups, CV_N_SPLITS, RANDOM_SEED)
    return X, y, groups, folds


def test_seven_algorithms_and_class_weights():
    models = get_models(RANDOM_SEED)
    assert len(models) == 7
    weighted = {n for n, m in models.items() if uses_class_weight(m)}
    assert weighted == {"Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF kernel)"}


def test_development_data_excludes_test_set(dev):
    X, _, _, _ = dev
    split = load_split_assignments()
    assert len(X) == 250
    assert not set(X.index) & set(split.index[split == "test"])


def test_folds_cover_everything_once_and_keep_cases_together(dev):
    X, _, groups, folds = dev
    assert len(folds) == 5
    val_positions = np.concatenate([va for _, va in folds])
    assert sorted(val_positions) == list(range(len(X)))       # each slide validated exactly once
    for tr, va in folds:
        assert not set(groups.iloc[tr]) & set(groups.iloc[va])


def test_folds_are_identical_on_every_call(dev):
    _, y, groups, folds = dev
    again = make_cv_folds(y, groups, CV_N_SPLITS, RANDOM_SEED)
    for (a_tr, a_va), (b_tr, b_va) in zip(folds, again):
        assert np.array_equal(a_tr, b_tr) and np.array_equal(a_va, b_va)


def test_preprocessing_is_fitted_on_training_fold_only(dev):
    X, y, _, folds = dev
    tr, _ = folds[0]
    pipe = fit_on_fold(get_models(RANDOM_SEED)["Logistic Regression"], X, y, tr)
    scaler = pipe.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(X["age"].iloc[tr].mean())
    assert scaler.mean_[0] != pytest.approx(X["age"].mean())  # not the full development data


def test_pipeline_starts_unfitted():
    with pytest.raises(NotFittedError):
        check_is_fitted(make_model_pipeline(get_models(RANDOM_SEED)["Random Forest"]))


def test_metrics_on_hand_made_example():
    # 2 ADENO (0), 2 SQUAMOUS (1); one mistake in each class
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 0], [0.1, 0.6, 0.9, 0.4])
    assert m["accuracy"] == 0.5
    assert m["balanced_accuracy"] == 0.5
    assert m["adeno_recall"] == 0.5 and m["squamous_recall"] == 0.5
    assert m["recall"] == m["squamous_recall"]          # SQUAMOUS is the positive class
    assert m["roc_auc"] == 0.75                          # 3 of 4 (squamous, adeno) pairs ranked right


def test_saved_comparison_has_all_models():
    assert MODEL_COMPARISON_PATH.exists(), "run src/run_model_development.py first"
    comparison = pd.read_csv(MODEL_COMPARISON_PATH, index_col="model")
    assert set(get_models(RANDOM_SEED)) | {BASELINE_NAME} == set(comparison.index)
    baseline = comparison.loc[BASELINE_NAME]
    assert baseline["val_balanced_accuracy_mean"] == 0.5
    assert baseline["val_squamous_recall_mean"] == 0.0

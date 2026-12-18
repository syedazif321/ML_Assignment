"""
Tests for Stage 6 hyperparameter tuning.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests -q
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from config import RANDOM_SEED, TUNED_CONFIG_PATH, TUNING_DIR
from tuning import (TUNED_MODELS, SampleWeightedClassifier, get_tuning_candidates, grid_size,
                    load_tuned_pipeline, select_config)


class RecordingClassifier(ClassifierMixin, BaseEstimator):
    """Remembers the sample weights it was given."""

    def fit(self, X, y, sample_weight=None):
        self.weights_ = sample_weight
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_sample_weights_come_from_the_training_y_only():
    y = np.array([0, 0, 0, 1])                       # 3:1, like a training fold
    model = SampleWeightedClassifier(RecordingClassifier(), class_weight="balanced").fit(
        np.zeros((4, 1)), y)
    w = model.estimator_.weights_
    assert np.allclose(w[y == 0], 4 / (2 * 3))       # n / (n_classes * n_class)
    assert np.allclose(w[y == 1], 4 / (2 * 1))
    # a different "fold" gives different weights: nothing is cached from elsewhere
    y2 = np.array([0, 1])
    w2 = clone(model).fit(np.zeros((2, 1)), y2).estimator_.weights_
    assert np.allclose(w2, 1.0)


def test_no_class_weight_means_plain_model():
    model = SampleWeightedClassifier(RecordingClassifier(), class_weight=None).fit(
        np.zeros((3, 1)), np.array([0, 0, 1]))
    assert model.estimator_.weights_ is None


def test_wrapper_is_unfitted_until_fit():
    with pytest.raises(NotFittedError):
        check_is_fitted(SampleWeightedClassifier(RecordingClassifier()))


def test_searches_are_modest():
    candidates = get_tuning_candidates(RANDOM_SEED)
    assert set(candidates) == set(TUNED_MODELS)
    assert all(grid_size(grid) <= 120 for _, grid in candidates.values())


def test_selection_rule_prefers_f1_among_near_ties():
    results = pd.DataFrame({
        "mean_test_balanced_accuracy": [0.84, 0.83, 0.70],
        "std_test_balanced_accuracy": [0.045, 0.04, 0.04],   # SE of best = 0.045/sqrt(5) = 0.020
        "mean_test_f1": [0.70, 0.78, 0.90],
        "mean_test_squamous_recall": [0.8, 0.9, 0.9],
    })
    chosen, pool = select_config(results, n_folds=5)
    assert list(pool.index) == [0, 1]   # 0.83 is within 0.020 of 0.84; 0.70 is not
    assert chosen == 1                  # higher F1 inside the pool


def test_saved_configs_rebuild_unfitted_pipelines():
    assert TUNED_CONFIG_PATH.exists(), "run src/run_tuning.py first"
    saved = json.loads(TUNED_CONFIG_PATH.read_text())
    assert saved["random_seed"] == RANDOM_SEED
    assert set(saved["models"]) == set(TUNED_MODELS)
    for name in TUNED_MODELS:
        pipe = load_tuned_pipeline(name, TUNED_CONFIG_PATH, RANDOM_SEED)
        for key, value in saved["models"][name].items():
            assert pipe.get_params()[key] == value
        with pytest.raises(NotFittedError):
            check_is_fitted(pipe)


def test_comparison_table_has_three_versions_per_model():
    table = pd.read_csv(TUNING_DIR / "default_vs_tuned.csv")
    assert set(table["model"]) == set(TUNED_MODELS)
    assert table.groupby("model")["version"].nunique().eq(3).all()
    nested = pd.read_csv(TUNING_DIR / "nested_cv_results.csv")
    assert nested.groupby("model")["fold"].nunique().eq(5).all()

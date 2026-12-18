"""
Tests for Stage 7 final evaluation artifacts.

These check the saved files. They never load the test FEATURES again: the
one evaluation on the test set happened in src/run_final_evaluation.py.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests -q
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.utils.validation import check_is_fitted

from config import (FINAL_EVAL_DIR, MODELS_DIR, PRIMARY_MODEL, SECONDARY_MODEL,
                    TUNED_CONFIG_PATH)
from data_loading import load_development_data, load_split_assignments
from final_evaluation import file_sha256, model_slug
from model_development import compute_metrics

MODELS = [PRIMARY_MODEL, SECONDARY_MODEL]


@pytest.fixture(scope="module", params=MODELS)
def saved(request):
    name = request.param
    path = MODELS_DIR / f"final_{model_slug(name)}.joblib"
    assert path.exists(), "run src/run_final_evaluation.py first"
    meta = json.loads((MODELS_DIR / f"final_{model_slug(name)}_metadata.json").read_text())
    return name, path, joblib.load(path), meta


def test_primary_and_secondary_are_the_pre_agreed_models():
    assert PRIMARY_MODEL == "Logistic Regression"
    assert SECONDARY_MODEL == "Random Forest"


def test_saved_model_matches_stage6_configuration(saved):
    name, path, model, meta = saved
    tuned = json.loads(TUNED_CONFIG_PATH.read_text())["models"][name]
    assert meta["hyperparameters"] == tuned
    for key, value in tuned.items():
        assert model.get_params()[key] == value
    assert meta["model_file_sha256"] == file_sha256(path)
    assert meta["n_training_samples"] == 250


def test_saved_pipeline_is_fitted_and_includes_preprocessing(saved):
    _, _, model, _ = saved
    assert list(model.named_steps) == ["preprocess", "model"]
    check_is_fitted(model)
    X_dev, _, _ = load_development_data()
    proba = model.predict_proba(X_dev.head(5))
    assert proba.shape == (5, 2) and np.allclose(proba.sum(axis=1), 1)


def test_missing_marker_input_is_handled(saved):
    """A request with markers left empty must work (they become 'not_tested')."""
    _, _, model, _ = saved
    row = pd.DataFrame([{"age": 60, "sex": "male", "site_group": "lung",
                         "site_laterality": "right", "site_lobe": "upper",
                         "ttf1_status": None, "napsin_a_status": None, "p40_status": None}])
    explicit = row.assign(ttf1_status="not_tested", napsin_a_status="not_tested",
                          p40_status="not_tested")
    assert np.allclose(model.predict_proba(row), model.predict_proba(explicit))


def test_predictions_cover_exactly_the_test_split():
    preds = pd.read_csv(FINAL_EVAL_DIR / "test_predictions.csv", index_col=0)
    split = load_split_assignments()
    test_ids = set(split.index[split == "test"])
    for name in MODELS:
        ids = set(preds.index[preds["model"] == name])
        assert ids == test_ids and len(ids) == 61


def test_saved_metrics_recompute_from_saved_predictions():
    preds = pd.read_csv(FINAL_EVAL_DIR / "test_predictions.csv", index_col=0)
    metrics = pd.read_csv(FINAL_EVAL_DIR / "test_metrics.csv")
    for name in MODELS:
        p = preds[preds["model"] == name]
        y = (p["true_label"] == "SQUAMOUS").astype(int)
        yhat = (p["predicted_label"] == "SQUAMOUS").astype(int)
        again = compute_metrics(y, yhat, p["p_squamous"])
        saved = metrics[metrics["model"] == name].set_index("metric")["test"]
        for metric, value in again.items():
            assert saved[metric] == pytest.approx(value, abs=1e-3)

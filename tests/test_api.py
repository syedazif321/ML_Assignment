"""
Tests for the Stage 8 FastAPI service.

Uses the real saved Stage 7 models (read-only) and mocked models for error handling.
Never touches the test split.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_api.py -q
"""

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import predictor
from api.main import create_app
from api.predictor import LoadedModel, ModelRegistry, _fitted_categories
from api.schemas import CATEGORY_VALUES
from api.settings import (MODEL_DIR, NO_MARKER_WARNING, SHORT_DISCLAIMER, TRAINING_AGE_MAX,
                          TRAINING_AGE_MIN)
from config import MODELS_DIR, PROCESSED_DIR

VALID = {"age": 62, "sex": "male", "site_group": "lung", "site_laterality": "right",
         "site_lobe": "upper", "ttf1_status": "negative", "napsin_a_status": "negative",
         "p40_status": "positive"}
NO_MARKERS = {**VALID, "ttf1_status": "not_tested", "napsin_a_status": "not_tested",
              "p40_status": "not_tested"}


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def detail_text(response) -> str:
    return json.dumps(response.json())


# ------------------------------------------------------------------ 1-3 basic endpoints
def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "not intended for clinical" in body["disclaimer"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "primary_model_ready": True,
                        "models": {"logistic_regression": "ready", "random_forest": "ready"}}


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["primary_model"] == "logistic_regression"
    assert body["classes"] == ["ADENO", "SQUAMOUS"]
    assert body["input_features"] == ["age", "sex", "site_group", "site_laterality", "site_lobe",
                                      "ttf1_status", "napsin_a_status", "p40_status"]
    assert body["models"]["logistic_regression"]["hyperparameters"] == {
        "model__C": 0.03, "model__penalty": "l2"}
    assert "not intended for clinical" in body["disclaimer"]


# ------------------------------------------------------------------ 4 valid prediction
def test_valid_prediction(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "Logistic Regression" and body["model_key"] == "logistic_regression"
    assert body["prediction"] in ("ADENO", "SQUAMOUS")
    assert body["disclaimer"] == SHORT_DISCLAIMER
    assert body["warnings"] == []


def test_api_returns_exactly_the_saved_pipeline_output(client):
    """No retraining or alteration: the API's numbers equal the saved model's own output."""
    import joblib
    pipe = joblib.load(MODELS_DIR / "final_logistic_regression.joblib")
    direct = pipe.predict_proba(pd.DataFrame([VALID]))[0]
    body = client.post("/predict", json=VALID).json()
    assert body["probabilities"]["ADENO"] == pytest.approx(direct[0])
    assert body["probabilities"]["SQUAMOUS"] == pytest.approx(direct[1])


# ------------------------------------------------------------------ 5-8 validation
@pytest.mark.parametrize("age", [-1, 121, "sixty", None])
def test_invalid_age(client, age):
    r = client.post("/predict", json={**VALID, "age": age})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "age"]


@pytest.mark.parametrize("sex", ["M", "unknown", "other", ""])
def test_invalid_sex(client, sex):
    r = client.post("/predict", json={**VALID, "sex": sex})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "sex"]


@pytest.mark.parametrize("value", ["pos", "weak", 1, "unknown"])
def test_invalid_marker_status(client, value):
    r = client.post("/predict", json={**VALID, "p40_status": value})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "p40_status"]


def test_equivocal_is_rejected_with_explanation(client):
    r = client.post("/predict", json={**VALID, "ttf1_status": "equivocal"})
    assert r.status_code == 422
    assert "never seen it" in r.json()["detail"][0]["msg"]


def test_invalid_site_category(client):
    r = client.post("/predict", json={**VALID, "site_group": "brain"})
    assert r.status_code == 422


@pytest.mark.parametrize("field", ["age", "sex", "site_group", "site_laterality", "site_lobe"])
def test_missing_required_input(client, field):
    payload = {k: v for k, v in VALID.items() if k != field}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "missing"


def test_unknown_field_is_rejected(client):
    r = client.post("/predict", json={**VALID, "p40": "positive"})
    assert r.status_code == 422


def test_case_and_spaces_are_normalised(client):
    a = client.post("/predict", json=VALID).json()
    b = client.post("/predict", json={**VALID, "sex": " Male", "p40_status": "POSITIVE"}).json()
    assert a["probabilities"] == b["probabilities"]


# ------------------------------------------------------------------ 9-10 no-marker warning
def test_no_marker_warning(client):
    body = client.post("/predict", json=NO_MARKERS).json()
    assert NO_MARKER_WARNING in body["warnings"]


def test_null_or_omitted_markers_mean_not_tested_never_negative(client):
    explicit = client.post("/predict", json=NO_MARKERS).json()
    omitted = client.post("/predict", json={k: v for k, v in VALID.items()
                                            if not k.endswith("_status")}).json()
    nulls = client.post("/predict", json={**VALID, "ttf1_status": None,
                                          "napsin_a_status": None, "p40_status": None}).json()
    negative = client.post("/predict", json={**VALID, "ttf1_status": "negative",
                                             "napsin_a_status": "negative",
                                             "p40_status": "negative"}).json()
    assert omitted["probabilities"] == explicit["probabilities"] == nulls["probabilities"]
    assert omitted["input_used"]["p40_status"] == "not_tested"
    assert omitted["probabilities"] != negative["probabilities"]
    assert NO_MARKER_WARNING in omitted["warnings"]
    assert any("not as negative" in w for w in omitted["warnings"])


@pytest.mark.parametrize("marker", ["ttf1_status", "napsin_a_status", "p40_status"])
def test_one_tested_marker_means_no_no_marker_warning(client, marker):
    body = client.post("/predict", json={**NO_MARKERS, marker: "negative"}).json()
    assert NO_MARKER_WARNING not in body["warnings"]


def test_age_outside_training_range_warns(client):
    body = client.post("/predict", json={**VALID, "age": 95}).json()
    assert any("outside the range seen in training" in w for w in body["warnings"])
    assert client.post("/predict", json=VALID).json()["warnings"] == []


# ------------------------------------------------------------------ 11-12 probabilities + mapping
@pytest.mark.parametrize("model", ["logistic_regression", "random_forest"])
@pytest.mark.parametrize("payload", [VALID, NO_MARKERS, {**VALID, "sex": "female", "age": 30}])
def test_probabilities_valid_and_consistent(client, model, payload):
    body = client.post(f"/predict?model={model}", json=payload).json()
    p = body["probabilities"]
    assert set(p) == {"ADENO", "SQUAMOUS"}
    assert all(0.0 <= v <= 1.0 for v in p.values())
    assert sum(p.values()) == pytest.approx(1.0)
    # the model's own decision rule (0.5 threshold) is unchanged
    assert body["prediction"] == ("SQUAMOUS" if p["SQUAMOUS"] > 0.5 else "ADENO")


def test_p40_positive_profile_is_squamous_and_ttf1_napsin_positive_is_adeno(client):
    sq = client.post("/predict", json=VALID).json()
    ad = client.post("/predict", json={**VALID, "ttf1_status": "positive",
                                       "napsin_a_status": "positive",
                                       "p40_status": "negative"}).json()
    assert sq["prediction"] == "SQUAMOUS" and ad["prediction"] == "ADENO"


class FakePipeline:
    """classes_ deliberately in REVERSE order: [1, 0]."""
    classes_ = np.array([1, 0])

    def predict_proba(self, X):
        return np.array([[0.8, 0.2]])      # P(class 1) = 0.8, P(class 0) = 0.2

    def predict(self, X):
        return np.array([1])


def test_class_mapping_follows_classes_not_position():
    fake = LoadedModel(key="logistic_regression", name="Fake", role="primary",
                       pipeline=FakePipeline(), class_names={0: "ADENO", 1: "SQUAMOUS"})
    with TestClient(create_app(registry=ModelRegistry({"logistic_regression": fake}))) as c:
        body = c.post("/predict", json=VALID).json()
    assert body["probabilities"] == {"SQUAMOUS": 0.8, "ADENO": 0.2}
    assert body["prediction"] == "SQUAMOUS"


# ------------------------------------------------------------------ 13-14 errors
def test_missing_model_files(tmp_path):
    with TestClient(create_app(model_dir=tmp_path)) as c:
        assert c.get("/").status_code == 200
        h = c.get("/health")
        assert h.status_code == 503
        assert h.json()["primary_model_ready"] is False
        r = c.post("/predict", json=VALID)
        assert r.status_code == 503
        assert r.json() == {"detail": "Model 'logistic_regression' is not available."}
        assert str(tmp_path) not in r.text and "Traceback" not in r.text


def test_tampered_model_file_is_refused(tmp_path):
    for f in MODELS_DIR.glob("final_logistic_regression*"):
        shutil.copy(f, tmp_path / f.name)
    (tmp_path / "final_logistic_regression.joblib").write_bytes(b"not a model")
    with TestClient(create_app(model_dir=tmp_path)) as c:
        r = c.post("/predict", json=VALID)
        assert r.status_code == 503
        assert str(tmp_path) not in r.text and "Traceback" not in r.text


def test_secondary_can_fail_while_primary_works(tmp_path):
    for f in MODELS_DIR.glob("final_logistic_regression*"):
        shutil.copy(f, tmp_path / f.name)
    with TestClient(create_app(model_dir=tmp_path)) as c:
        assert c.get("/health").json()["models"] == {"logistic_regression": "ready",
                                                     "random_forest": "unavailable"}
        assert c.post("/predict", json=VALID).status_code == 200
        assert c.post("/predict?model=random_forest", json=VALID).status_code == 503


@pytest.mark.parametrize("name", ["svm", "Logistic Regression", "../etc", ""])
def test_invalid_model_selection(client, name):
    r = client.post(f"/predict?model={name}", json=VALID)
    assert r.status_code == 422


def test_unexpected_error_hides_details():
    class Broken(FakePipeline):
        def predict_proba(self, X):
            raise RuntimeError("secret internal detail /home/x")
    fake = LoadedModel(key="logistic_regression", name="Broken", role="primary",
                       pipeline=Broken(), class_names={0: "ADENO", 1: "SQUAMOUS"})
    app = create_app(registry=ModelRegistry({"logistic_regression": fake}))
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/predict", json=VALID)
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal server error."}


# ------------------------------------------------------------------ 15 secondary model
def test_secondary_model_prediction(client):
    body = client.post("/predict?model=random_forest", json=VALID).json()
    assert body["model"] == "Random Forest" and body["model_key"] == "random_forest"


# ------------------------------------------------------------------ integrity
def test_models_loaded_once_not_per_request(monkeypatch):
    calls = []
    real_load = predictor.joblib.load
    monkeypatch.setattr(predictor.joblib, "load", lambda p: calls.append(p) or real_load(p))
    with TestClient(create_app()) as c:
        for _ in range(5):
            c.post("/predict", json=VALID)
            c.post("/predict?model=random_forest", json=VALID)
    assert len(calls) == 2


def test_schema_categories_equal_fitted_pipeline_categories():
    import joblib
    for stem in ["final_logistic_regression", "final_random_forest"]:
        fitted = _fitted_categories(joblib.load(MODELS_DIR / f"{stem}.joblib"))
        assert {k: sorted(v) for k, v in fitted.items()} == \
               {k: sorted(v) for k, v in CATEGORY_VALUES.items()}


def test_model_files_unchanged():
    for stem in ["final_logistic_regression", "final_random_forest"]:
        meta = json.loads((MODEL_DIR / f"{stem}_metadata.json").read_text())
        digest = hashlib.sha256((MODEL_DIR / f"{stem}.joblib").read_bytes()).hexdigest()
        assert digest == meta["model_file_sha256"]


@pytest.mark.skipif(not (PROCESSED_DIR / "X.csv").exists(), reason="training data not present")
def test_documented_training_age_range_matches_data():
    ages = pd.read_csv(PROCESSED_DIR / "X.csv")["age"]
    assert (ages.min(), ages.max()) == (TRAINING_AGE_MIN, TRAINING_AGE_MAX)

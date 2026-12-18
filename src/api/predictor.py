"""
Loading the saved Stage 7 pipelines and making predictions with them.

Nothing here trains or changes a model: the .joblib pipelines (fitted
preprocessing + model) are loaded once and only predict / predict_proba is called.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import ALL_FEATURES

from .schemas import CATEGORY_VALUES, MARKER_FIELDS, PredictionRequest
from .settings import (MODEL_FILES, NO_MARKER_WARNING, SHORT_DISCLAIMER, TRAINING_AGE_MAX,
                       TRAINING_AGE_MIN)

logger = logging.getLogger("api.predictor")


class ModelUnavailableError(Exception):
    """Raised when a requested model is not loaded. The message is safe to show users."""


@dataclass
class LoadedModel:
    key: str
    name: str
    role: str
    pipeline: object
    class_names: dict[int, str]          # model class value -> label, from the metadata
    metadata: dict = field(default_factory=dict)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fitted_categories(pipeline) -> dict[str, list[str]]:
    """Category lists learned by every OneHotEncoder inside the saved pipeline."""
    ct = pipeline.named_steps["preprocess"]
    out = {}
    for name, transformer, columns in ct.transformers_:
        if name == "remainder" or not hasattr(transformer, "named_steps"):
            continue
        encoder = transformer.named_steps.get("one_hot")
        if encoder is not None:
            out.update({c: list(cats) for c, cats in zip(columns, encoder.categories_)})
    return out


def check_pipeline_matches_schema(pipeline) -> None:
    """The API's accepted inputs must be exactly what the fitted pipeline expects."""
    if list(pipeline.feature_names_in_) != ALL_FEATURES:
        raise ValueError("model input features differ from the API schema")
    fitted = _fitted_categories(pipeline)
    for feature, allowed in CATEGORY_VALUES.items():
        if sorted(fitted.get(feature, [])) != sorted(allowed):
            raise ValueError(f"categories for {feature} differ from the API schema")


def load_model(key: str, model_dir: Path) -> LoadedModel:
    stem = MODEL_FILES[key]
    model_path = model_dir / f"{stem}.joblib"
    meta_path = model_dir / f"{stem}_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"{key}: model or metadata file not found")
    metadata = json.loads(meta_path.read_text())
    if _sha256(model_path) != metadata["model_file_sha256"]:
        raise ValueError(f"{key}: model file does not match the hash recorded at training time")
    pipeline = joblib.load(model_path)
    check_pipeline_matches_schema(pipeline)
    class_names = {int(k): v for k, v in metadata["classes"].items()}
    if sorted(int(c) for c in pipeline.classes_) != sorted(class_names):
        raise ValueError(f"{key}: model classes do not match its metadata")
    return LoadedModel(key=key, name=metadata["model"], role=metadata["role"],
                       pipeline=pipeline, class_names=class_names, metadata=metadata)


class ModelRegistry:
    """All models, loaded once at startup. A model that fails to load is recorded, not fatal."""

    def __init__(self, models: dict[str, LoadedModel], errors: dict[str, str] | None = None):
        self.models = models
        self.errors = errors or {}

    @classmethod
    def load(cls, model_dir: Path) -> "ModelRegistry":
        models, errors = {}, {}
        for key in MODEL_FILES:
            try:
                models[key] = load_model(key, model_dir)
                logger.info("loaded model %s", key)
            except Exception:   # noqa: BLE001 - record and keep serving the other models
                logger.exception("could not load model %s", key)   # full detail in server log only
                errors[key] = "not available"
        return cls(models, errors)

    def is_ready(self, key: str) -> bool:
        return key in self.models

    def get(self, key: str) -> LoadedModel:
        if key not in self.models:
            raise ModelUnavailableError(f"Model '{key}' is not available.")
        return self.models[key]


def build_features(request: PredictionRequest) -> tuple[pd.DataFrame, list[str]]:
    """
    One-row DataFrame in the training column order, plus input warnings.
    Missing markers become 'not_tested' (the Stage 3 rule; never 'negative').
    """
    values = request.model_dump()
    warnings = []
    for marker in MARKER_FIELDS:
        if values[marker] is None:
            values[marker] = "not_tested"
            warnings.append(f"{marker} was not provided and was treated as 'not_tested' "
                            "(not as negative).")
    if all(values[m] == "not_tested" for m in MARKER_FIELDS):
        warnings.insert(0, NO_MARKER_WARNING)
    if not TRAINING_AGE_MIN <= values["age"] <= TRAINING_AGE_MAX:
        warnings.append(f"Age {values['age']:g} is outside the range seen in training "
                        f"({TRAINING_AGE_MIN}-{TRAINING_AGE_MAX}); the model is extrapolating.")
    return pd.DataFrame([values], columns=ALL_FEATURES), warnings


def predict(model: LoadedModel, request: PredictionRequest) -> dict:
    X, warnings = build_features(request)
    proba = model.pipeline.predict_proba(X)[0]
    # Probability positions follow the model's classes_, not an assumed order.
    probabilities = {model.class_names[int(c)]: float(p)
                     for c, p in zip(model.pipeline.classes_, proba)}
    # The model's own predict(): the same decision rule as in training and evaluation.
    predicted = model.class_names[int(model.pipeline.predict(X)[0])]
    return {
        "prediction": predicted,
        "probabilities": probabilities,
        "model": model.name,
        "model_key": model.key,
        "input_used": X.iloc[0].to_dict(),
        "warnings": warnings,
        "disclaimer": SHORT_DISCLAIMER,
    }


def model_info(registry: ModelRegistry) -> dict:
    info = {}
    for key, m in registry.models.items():
        info[key] = {"name": m.name, "role": m.role,
                     "classes": [m.class_names[int(c)] for c in m.pipeline.classes_],
                     "positive_class": m.metadata.get("positive_class"),
                     "hyperparameters": m.metadata.get("hyperparameters"),
                     "decision_threshold": m.metadata.get("decision_threshold"),
                     "n_training_samples": m.metadata.get("n_training_samples"),
                     "fitted_categories": _fitted_categories(m.pipeline)}
    return info

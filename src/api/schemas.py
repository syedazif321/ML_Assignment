"""
Pydantic request / response schemas.

The allowed category values below are the ones the fitted pipelines learned
(OneHotEncoder.categories_ of the saved Stage 7 models). predictor.py checks at
startup that they still match the loaded models, so they cannot drift apart.
"""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .settings import AGE_MAX, AGE_MIN

Sex = Literal["female", "male"]
SiteGroup = Literal["lung", "airway_hilar", "pleura_or_lymph_node", "other_or_unknown"]
SiteLaterality = Literal["left", "right", "unspecified"]
SiteLobe = Literal["upper", "middle", "lower", "unknown"]
MarkerStatus = Literal["positive", "negative", "not_tested"]

# Feature name -> allowed values (used for the startup consistency check and /model-info).
CATEGORY_VALUES = {
    "sex": list(Sex.__args__),
    "site_group": list(SiteGroup.__args__),
    "site_laterality": list(SiteLaterality.__args__),
    "site_lobe": list(SiteLobe.__args__),
    "ttf1_status": list(MarkerStatus.__args__),
    "napsin_a_status": list(MarkerStatus.__args__),
    "p40_status": list(MarkerStatus.__args__),
}
MARKER_FIELDS = ["ttf1_status", "napsin_a_status", "p40_status"]

EQUIVOCAL_MESSAGE = (
    "'equivocal' is a valid marker state in this project, but no equivocal results were "
    "present in the training data, so the model has never seen it and cannot use it. "
    "Allowed values: 'positive', 'negative', 'not_tested' (or null)."
)


class ModelKey(str, Enum):
    logistic_regression = "logistic_regression"
    random_forest = "random_forest"


class PredictionRequest(BaseModel):
    """The eight engineered features used in training (see data_dictionary.md)."""

    model_config = ConfigDict(
        extra="forbid",   # a misspelled field name is an error, not silently ignored
        json_schema_extra={"examples": [{
            "age": 62, "sex": "male", "site_group": "lung", "site_laterality": "right",
            "site_lobe": "upper", "ttf1_status": "negative", "napsin_a_status": "negative",
            "p40_status": "positive",
        }]},
    )

    age: float = Field(..., ge=AGE_MIN, le=AGE_MAX, description="Age in years (0-120).")
    sex: Sex
    site_group: SiteGroup = Field(..., description="Simplified biopsy site.")
    site_laterality: SiteLaterality
    site_lobe: SiteLobe
    ttf1_status: Optional[MarkerStatus] = Field(
        None, description="IHC result. null or omitted = not_tested (never negative).")
    napsin_a_status: Optional[MarkerStatus] = Field(
        None, description="IHC result. null or omitted = not_tested (never negative).")
    p40_status: Optional[MarkerStatus] = Field(
        None, description="IHC result. null or omitted = not_tested (never negative).")

    @field_validator("sex", "site_group", "site_laterality", "site_lobe", mode="before")
    @classmethod
    def normalise_category(cls, value):
        """'Male ' -> 'male'. Only case and surrounding spaces; no other guessing."""
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator(*MARKER_FIELDS, mode="before")
    @classmethod
    def normalise_marker(cls, value):
        if isinstance(value, str):
            value = value.strip().lower()
            if value == "equivocal":
                raise ValueError(EQUIVOCAL_MESSAGE)
        return value


class PredictionResponse(BaseModel):
    prediction: Literal["ADENO", "SQUAMOUS"]
    probabilities: dict[str, float] = Field(
        ..., description="Probability per class, from the fitted model; sums to 1.")
    model: str
    model_key: ModelKey
    input_used: dict[str, float | str] = Field(
        ..., description="The features as passed to the model (missing markers -> not_tested).")
    warnings: list[str]
    disclaimer: str


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    primary_model_ready: bool
    models: dict[str, Literal["ready", "unavailable"]]

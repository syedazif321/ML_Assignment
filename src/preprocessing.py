"""
Learned preprocessing steps, defined as an UNFITTED scikit-learn ColumnTransformer.

Why unfitted? Imputation (the median age) and scaling (mean / std of age) learn
numbers from the data. If they were fitted on all 311 rows, the test rows would
influence training: a small leak. They must be fitted inside each training fold
only, which a Pipeline does automatically when we call pipeline.fit(X_train, y_train).
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["age"]
CATEGORICAL_FEATURES = ["sex", "site_group", "site_laterality", "site_lobe"]
MARKER_FEATURES = ["ttf1_status", "napsin_a_status", "p40_status"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + MARKER_FEATURES


def none_to_nan(X: pd.DataFrame) -> pd.DataFrame:
    """
    SimpleImputer recognises NaN but not Python None (which JSON/API input produces).
    Without this, None would silently become its own category called "None".
    A named function (not a lambda) so the fitted pipeline can be saved with joblib.
    """
    return pd.DataFrame(X).where(pd.notna(X), np.nan)


def _to_nan_step() -> FunctionTransformer:
    return FunctionTransformer(none_to_nan, feature_names_out="one-to-one")


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """
    numeric     : median imputation -> standard scaling (scaling optional; trees don't need it)
    categorical : fill missing with "unknown" -> one-hot
    markers     : fill missing with "not_tested" -> one-hot
                  (feature engineering already maps NaN to "not_tested"; this guards
                   against new data, e.g. an API request without a marker)
    handle_unknown="ignore": a category never seen in training becomes all zeros
    instead of crashing the model.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    def one_hot() -> OneHotEncoder:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", Pipeline([
                ("none_to_nan", _to_nan_step()),
                ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("one_hot", one_hot()),
            ]), CATEGORICAL_FEATURES),
            ("markers", Pipeline([
                ("none_to_nan", _to_nan_step()),
                ("impute", SimpleImputer(strategy="constant", fill_value="not_tested")),
                ("one_hot", one_hot()),
            ]), MARKER_FEATURES),
        ],
        remainder="drop",                # any other column (ids, text) can never reach a model
        verbose_feature_names_out=True,  # output names like "markers__p40_status_positive"
    )


def make_model_pipeline(model, scale_numeric: bool = True) -> Pipeline:
    """preprocessing + model as ONE object, so .fit() fits both on training data only."""
    return Pipeline([("preprocess", build_preprocessor(scale_numeric)), ("model", model)])

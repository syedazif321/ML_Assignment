"""Single place that reads data files, so every stage loads them the same way."""

import pandas as pd

from config import (CSV_ENCODING, GROUP_COLUMN, PROCESSED_DIR, RAW_DATA_PATH,
                    SPLIT_ASSIGNMENTS_PATH)

SPLIT_NAMES = ("train", "validation", "test")


def load_raw() -> pd.DataFrame:
    """Return the CSV exactly as stored on disk. Callers must not write it back."""
    return pd.read_csv(RAW_DATA_PATH, encoding=CSV_ENCODING)


def load_processed() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Stage 3 outputs, all indexed by slide_id:
        X       engineered features (human-readable; not yet encoded/scaled)
        y       target, 1 = SQUAMOUS, 0 = ADENO
        groups  case_id, used only for group-aware splitting
    """
    X = pd.read_csv(PROCESSED_DIR / "X.csv", index_col="slide_id")
    y = pd.read_csv(PROCESSED_DIR / "y.csv", index_col="slide_id")["target"]
    groups = pd.read_csv(PROCESSED_DIR / "groups.csv", index_col="slide_id")[GROUP_COLUMN]
    if not (X.index.equals(y.index) and X.index.equals(groups.index)):
        raise ValueError("X, y and groups are not aligned by slide_id")
    return X, y, groups


def load_split_assignments() -> pd.Series:
    """slide_id -> 'train' / 'validation' / 'test' (Stage 4 output)."""
    return pd.read_csv(SPLIT_ASSIGNMENTS_PATH, index_col="slide_id")["split"]


def load_split(name: str, final_evaluation: bool = False
               ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    X, y, groups for one split.

    The test set is locked: it is returned only when final_evaluation=True, so it
    cannot be used by accident while choosing or tuning models.
    """
    if name not in SPLIT_NAMES:
        raise ValueError(f"unknown split {name!r}; expected one of {SPLIT_NAMES}")
    if name == "test" and not final_evaluation:
        raise PermissionError("The test set is reserved for the final evaluation. "
                              "Call load_split('test', final_evaluation=True) only then.")
    X, y, groups = load_processed()
    ids = load_split_assignments()
    ids = ids[ids == name].index
    return X.loc[ids], y.loc[ids], groups.loc[ids]


def load_development_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Train + validation (250 slides) for cross-validation. The test split is never requested."""
    X_tr, y_tr, g_tr = load_split("train")
    X_va, y_va, g_va = load_split("validation")
    return pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va]), pd.concat([g_tr, g_va])

"""
Stratified, group-aware train / validation / test split.

Two passes of StratifiedGroupKFold:
  1. all data       -> 5 folds; one fold (~20%) becomes TEST
  2. remaining data -> k folds; one fold becomes VALIDATION, the rest TRAIN
"Group-aware": every slide of a case_id lands in the same split.
"Stratified":  each split keeps roughly the same ADENO/SQUAMOUS ratio.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _hold_out_one_fold(y: pd.Series, groups: pd.Series, fraction: float, seed: int
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Return (kept positions, held-out positions); held-out is ~`fraction` of the rows."""
    n_splits = max(2, round(1 / fraction))   # 0.20 -> 5 folds; one fold = 20%
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    kept, held_out = next(splitter.split(np.zeros(len(y)), y, groups))
    return kept, held_out


def make_splits(y: pd.Series, groups: pd.Series, test_fraction: float,
                validation_fraction: float, seed: int) -> pd.Series:
    """
    Return a Series (index = slide_id) with values 'train' / 'validation' / 'test'.
    `validation_fraction` is a share of the WHOLE dataset (e.g. 0.15).
    """
    if not y.index.equals(groups.index):
        raise ValueError("y and groups must share the same index")

    # Pass 1: test set
    rest, test = _hold_out_one_fold(y, groups, test_fraction, seed)

    # Pass 2: validation from what is left. 0.15 of all = 0.1875 of the remaining 80%.
    val_share_of_rest = validation_fraction / (1 - test_fraction)
    y_rest, g_rest = y.iloc[rest], groups.iloc[rest]
    train_r, val_r = _hold_out_one_fold(y_rest, g_rest, val_share_of_rest, seed)

    split = pd.Series("train", index=y.index, name="split")
    split.iloc[test] = "test"
    split.iloc[rest[val_r]] = "validation"   # positions relative to the full data
    return split


def split_summary(y: pd.Series, groups: pd.Series, split: pd.Series) -> pd.DataFrame:
    """Counts and percentages per split (the table shown in the report)."""
    rows = []
    for name in ["train", "validation", "test"]:
        ids = split.index[split == name]
        yy = y.loc[ids]
        rows.append({
            "split": name,
            "total samples": len(ids),
            "% of data": round(len(ids) / len(y) * 100, 1),
            "ADENO": int((yy == 0).sum()),
            "SQUAMOUS": int((yy == 1).sum()),
            "% SQUAMOUS": round(yy.mean() * 100, 1),
            "unique cases": groups.loc[ids].nunique(),
        })
    rows.append({"split": "ALL", "total samples": len(y), "% of data": 100.0,
                 "ADENO": int((y == 0).sum()), "SQUAMOUS": int((y == 1).sum()),
                 "% SQUAMOUS": round(y.mean() * 100, 1), "unique cases": groups.nunique()})
    return pd.DataFrame(rows).set_index("split")

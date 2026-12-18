"""
Tests for Stage 4 splitting.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests -q
"""

import pandas as pd
import pytest

from config import (RANDOM_SEED, SPLIT_ASSIGNMENTS_PATH, TEST_FRACTION,
                    VALIDATION_FRACTION)
from data_loading import load_processed, load_split, load_split_assignments
from splitting import make_splits

SPLITS = ["train", "validation", "test"]


@pytest.fixture(scope="module")
def data():
    X, y, groups = load_processed()
    split = make_splits(y, groups, TEST_FRACTION, VALIDATION_FRACTION, RANDOM_SEED)
    return X, y, groups, split


def test_no_case_in_two_splits(data):
    _, _, groups, split = data
    cases_per_group = pd.DataFrame({"g": groups, "s": split}).groupby("g")["s"].nunique()
    assert (cases_per_group == 1).all()


def test_every_sample_exactly_once(data):
    X, _, _, split = data
    assert split.index.equals(X.index)
    assert split.isin(SPLITS).all()
    assert split.value_counts().sum() == len(X) == 311


def test_sizes_close_to_targets(data):
    _, _, _, split = data
    share = split.value_counts(normalize=True)
    assert abs(share["test"] - 0.20) < 0.03
    assert abs(share["validation"] - 0.15) < 0.03
    assert abs(share["train"] - 0.65) < 0.03


def test_class_balance_similar_everywhere(data):
    _, y, _, split = data
    overall = y.mean()
    for name in SPLITS:
        assert abs(y[split == name].mean() - overall) < 0.05


def test_reproducible_with_seed_and_changes_with_other_seed(data):
    _, y, groups, split = data
    assert make_splits(y, groups, TEST_FRACTION, VALIDATION_FRACTION, RANDOM_SEED).equals(split)
    other = make_splits(y, groups, TEST_FRACTION, VALIDATION_FRACTION, RANDOM_SEED + 1)
    assert not other.equals(split)


def test_saved_file_matches_fresh_split(data):
    _, _, _, split = data
    assert SPLIT_ASSIGNMENTS_PATH.exists(), "run src/run_splitting.py first"
    saved = load_split_assignments()
    assert saved.sort_index().equals(split.sort_index())


def test_test_set_is_locked():
    with pytest.raises(PermissionError):
        load_split("test")
    X_test, y_test, g_test = load_split("test", final_evaluation=True)
    assert len(X_test) == len(y_test) == len(g_test) > 0


def test_load_split_is_aligned():
    X_tr, y_tr, g_tr = load_split("train")
    assert X_tr.index.equals(y_tr.index) and X_tr.index.equals(g_tr.index)


def test_toy_groups_never_split():
    """Hand-made data: 3 slides per case must always stay together."""
    ids = [f"s{i}" for i in range(60)]
    y = pd.Series([i % 2 for i in range(20) for _ in range(3)], index=ids)
    groups = pd.Series([f"case{i // 3}" for i in range(60)], index=ids)
    split = make_splits(y, groups, 0.2, 0.15, seed=0)
    assert (pd.DataFrame({"g": groups, "s": split}).groupby("g")["s"].nunique() == 1).all()

"""
Stage 4: create, verify and save the train / validation / test split.

No model is trained and nothing is fitted. Only slide_ids are saved (the
processed data is not copied). Run from the project root:

    .venv/bin/python src/run_splitting.py

Outputs:
    data/splits/split_assignments.csv     slide_id, case_id, split
    reports/splitting/split_summary.csv   counts per split
    reports/splitting/splitting_report.txt
"""

import json

import pandas as pd

from reporting import RunLog
from config import (GROUP_COLUMN, PROCESSED_DIR, RANDOM_SEED, SPLIT_ASSIGNMENTS_PATH,
                    SPLITS_DIR, SPLITS_REPORT_DIR, TEST_FRACTION, VALIDATION_FRACTION)
from data_loading import load_processed
from splitting import make_splits, split_summary

_RUN = RunLog(width=80)
out, section, check = _RUN.out, _RUN.section, _RUN.check


def main() -> None:
    pd.set_option("display.width", 200)
    X, y, groups = load_processed()
    out(f"Loaded processed data: X {X.shape}, y {y.shape}, groups {groups.shape}")
    out(f"Seed: {RANDOM_SEED}   target fractions: train {1 - TEST_FRACTION - VALIDATION_FRACTION:.2f}"
        f" / validation {VALIDATION_FRACTION:.2f} / test {TEST_FRACTION:.2f}")

    split = make_splits(y, groups, TEST_FRACTION, VALIDATION_FRACTION, RANDOM_SEED)

    section("1. SPLIT SUMMARY")
    summary = split_summary(y, groups, split)
    out(summary)

    section("2. AUTOMATED CHECKS")
    sets = {n: set(groups[split == n]) for n in ["train", "validation", "test"]}
    check(not sets["train"] & sets["validation"], "no case_id shared by train and validation")
    check(not sets["train"] & sets["test"], "no case_id shared by train and test")
    check(not sets["validation"] & sets["test"], "no case_id shared by validation and test")
    check(split.index.equals(X.index), "every sample has exactly one split label (index = X index)")
    check(split.isin(["train", "validation", "test"]).all(), "only valid split names")
    check(summary.loc[["train", "validation", "test"], "total samples"].sum() == len(X),
          f"no sample lost or duplicated ({len(X)} = sum of splits)")
    check(X.index.is_unique, "slide_ids are unique")
    check(X.index.equals(y.index) and X.index.equals(groups.index),
          "X, y and groups aligned by slide_id")
    overall = y.mean() * 100
    for n in ["train", "validation", "test"]:
        pct = summary.loc[n, "% SQUAMOUS"]
        check(abs(pct - overall) <= 5, f"{n}: % SQUAMOUS {pct} within 5 points of overall {overall:.1f}")
    again = make_splits(y, groups, TEST_FRACTION, VALIDATION_FRACTION, RANDOM_SEED)
    check(again.equals(split), f"re-running with seed {RANDOM_SEED} gives the identical split")
    for case in ["IN Lungs-0518", "IN Lungs-0607"]:
        where = split[groups == case].unique()
        check(len(where) == 1, f"both slides of {case} are in the same split ({where[0]})")

    section("3. ARE THE SPLITS REPRESENTATIVE? (% of slides in each split)")
    for col in ["sex", "site_group", "p40_status", "ttf1_status"]:
        tab = (pd.crosstab(X[col], split, normalize="columns") * 100).round(1)
        out(f"\n--- {col} ---")
        out(tab[["train", "validation", "test"]])
    out("\nAge (mean):")
    out(X.groupby(split)["age"].mean().round(1))

    flags = pd.read_csv(PROCESSED_DIR / "quality_flags.csv", index_col="slide_id")
    flagged = flags.index[flags["n_flags"] > 0]
    out("\nWhere the flagged (questionable) slides landed:")
    out(split.loc[flagged].value_counts())
    out(pd.DataFrame({"split": split.loc[["IN Lungs-0028", "IN Lungs-0163"]]}))

    section("4. SAVING")
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({GROUP_COLUMN: groups, "split": split}).to_csv(SPLIT_ASSIGNMENTS_PATH)
    summary.to_csv(SPLITS_REPORT_DIR / "split_summary.csv")
    (SPLITS_DIR / "split_config.json").write_text(json.dumps({
        "method": "StratifiedGroupKFold twice (test fold, then validation fold)",
        "random_seed": RANDOM_SEED,
        "test_fraction_target": TEST_FRACTION,
        "validation_fraction_target": VALIDATION_FRACTION,
        "group_column": GROUP_COLUMN,
        "stratify_on": "target (1 = SQUAMOUS)",
        "counts": summary["total samples"].to_dict(),
    }, indent=2))
    out(f"Saved {SPLIT_ASSIGNMENTS_PATH.relative_to(SPLITS_DIR.parent.parent)} "
        f"and split_config.json; report in reports/splitting/")
    _RUN.save(SPLITS_REPORT_DIR / "splitting_report.txt")


if __name__ == "__main__":
    main()

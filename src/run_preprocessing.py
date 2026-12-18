"""
Stage 3: data cleaning, marker audit + approved corrections, feature engineering.

No model is trained, no train/test split is made, and the raw CSV is not modified.
Learned steps (imputation, scaling, encoding) are only DEFINED (preprocessing.py).

Run from the project root:
    .venv/bin/python src/run_preprocessing.py

Outputs:
    data/processed/X.csv                     engineered features (index: slide_id)
    data/processed/y.csv                     label + target (1 = SQUAMOUS)
    data/processed/groups.csv                case_id for group-based splitting
    data/processed/quality_flags.csv         questionable rows (NOT removed)
    reports/preprocessing/correction_log.csv          corrections actually APPLIED
    reports/preprocessing/marker_correction_audit.csv every proposal + decision
    reports/preprocessing/data_dictionary.md / .csv
    reports/preprocessing/preprocessing_report.txt
"""

import re

import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from cleaning import (detect_site_ihc_swap, parse_age_sex, quality_flags,
                      text_consistency_report)
from reporting import RunLog
from config import (APPLIED_CORRECTION_CATEGORIES, APPROVE_SITE_IHC_SWAP,
                    APPROVED_MARKER_CORRECTION_SLIDES, EXCLUDED_SPARSE_MARKERS,
                    GROUP_COLUMN, MARKER_COLUMNS, POSITIVE_CLASS,
                    PREPROCESSING_REPORT_DIR, PRIMARY_MARKERS, PROCESSED_DIR, TARGET)
from data_dictionary import build_dictionary
from data_loading import load_raw
from feature_engineering import (build_feature_table, marker_feature_name,
                                 marker_states_from_structured)
from ihc_parsing import NOT_MENTIONED, parse_ihc
from marker_audit import (agreement_summary, apply_approved_corrections,
                          build_marker_audit, ihc_text_with_swap_fix, state_to_value)
from preprocessing import ALL_FEATURES, build_preprocessor

_RUN = RunLog()
out, section, check = _RUN.out, _RUN.section, _RUN.check


def one_line(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\s*\n\s*", " / ", regex=True)


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\u2013\u2014:]", "-", str(text).lower()))


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", 70)

    raw = load_raw()
    raw_snapshot = raw.copy(deep=True)
    out(f"Loaded raw CSV: {raw.shape[0]} rows x {raw.shape[1]} columns")

    # ================================================================ 1. cleaning checks
    section("1. TEXT CONSISTENCY CHECKS (raw text columns)")
    out(text_consistency_report(raw))
    out(f"\nlabel values exactly as stored: {sorted(raw[TARGET].unique())}")

    section("2. AGE/SEX: before -> after")
    age_sex = parse_age_sex(raw["Age/Sex"])
    examples = pd.concat([raw[["slide_id", "Age/Sex"]], age_sex], axis=1)
    out(examples[examples["age_sex_nonstandard"]])
    out(examples[~examples["age_sex_nonstandard"]].head(3))

    section("3. SITE/LOCATION <-> IHC SWAP (row 0594)")
    swapped = detect_site_ihc_swap(raw)
    out(one_line(raw.loc[swapped, ["slide_id", "SITE/LOCATION", "IHC"]].stack()).unstack())
    out(f"APPROVE_SITE_IHC_SWAP = {APPROVE_SITE_IHC_SWAP} -> "
        + ("site read from the IHC column" if APPROVE_SITE_IHC_SWAP
           else "site treated as unknown (marker text is never interpreted as a site)"))

    # ================================================================ 2. markers
    section("4. MARKER AUDIT: every proposal and its decision")
    audit, _ = build_marker_audit(raw)
    out("Agreement where BOTH structured column and IHC text give a clear result:")
    out(agreement_summary(raw, build_marker_audit(raw)[1]))
    states, log, audit = apply_approved_corrections(
        raw, audit, PRIMARY_MARKERS, APPROVED_MARKER_CORRECTION_SLIDES,
        APPLIED_CORRECTION_CATEGORIES)
    out("\nAudit items by category and decision:")
    out(pd.crosstab([audit["category"]], audit["decision"], margins=True))

    section("5. CORRECTION LOG (values actually changed)")
    out(log[["slide_id", "label", "marker", "correction_type", "original_value",
             "corrected_state", "reason"]].to_string(max_colwidth=95))
    out("\nCorrections per slide:")
    out(log.groupby("slide_id")["marker"].apply(", ".join))
    approved_no_change = sorted(set(APPROVED_MARKER_CORRECTION_SLIDES) - set(log["slide_id"]))
    out(f"Approved slides with nothing to correct: {approved_no_change}")
    for s in approved_no_change:
        out(f"   {s}: IHC text = {one_line(raw.loc[raw.slide_id == s, 'IHC']).iloc[0]}")

    section("5b. VERIFYING THE CORRECTION LOG")
    structured = marker_states_from_structured(raw)
    changed = (states != structured)
    changed_pairs = {(raw.at[i, "slide_id"], m) for i, m in changed.stack()[lambda s: s].index}
    logged_pairs = set(zip(log["slide_id"], log["marker"]))
    check(changed_pairs == logged_pairs,
          f"every changed marker value is in the log, and nothing else changed ({len(log)} values)")
    check(log["slide_id"].isin(APPROVED_MARKER_CORRECTION_SLIDES).all(),
          "only approved slides were corrected")
    check(log["marker"].isin(PRIMARY_MARKERS).all(),
          "only primary markers (TTF1, Napsin A, p40) were corrected")
    check(~log["corrected_state"].eq("equivocal").any(),
          "no equivocal reading was applied")
    texts = ihc_text_with_swap_fix(raw).set_axis(raw["slide_id"])
    clear = log[log["correction_type"].isin(["untransferred", "conflict"])]
    check(all(squash(e) in squash(texts[s]) for s, e in zip(clear["slide_id"], clear["evidence"])),
          f"evidence text is found verbatim in the source IHC report ({len(clear)} values)")
    unsup = log[log["correction_type"] == "unsupported"]
    check(all(parse_ihc(texts[s])[m].status == NOT_MENTIONED
              for s, m in zip(unsup["slide_id"], unsup["marker"])),
          f"'unsupported' corrections: marker truly absent from the IHC report ({len(unsup)} value)")
    out("\nAudit items NOT applied (pending, recorded in marker_correction_audit.csv):")
    pending = audit[audit["decision"] != "approved - applied"]
    out(pending[["slide_id", "label", "marker", "category", "original_value", "proposed_state"]])

    # ================================================================ 3. features
    section("6. FEATURE TABLE")
    X = build_feature_table(raw, states, APPROVE_SITE_IHC_SWAP)
    out(f"Shape: {X.shape}  (rows x features)")
    out(X.head(5))

    out("\nSite before -> after (lingula, lobe and swapped-row examples):")
    show = ["IN Lungs-0001", "IN Lungs-0003", "IN Lungs-0013", "IN Lungs-0546",
            raw.loc[raw["SITE/LOCATION"].str.contains("ingul", na=False), "slide_id"].tolist(),
            raw.loc[raw["SITE/LOCATION"].str.contains("middle", case=False, na=False), "slide_id"].iloc[0],
            raw.loc[raw["SITE/LOCATION"].str.contains("alveolus", case=False, na=False), "slide_id"].iloc[0],
            "IN Lungs-0594"]
    ids = [s for item in show for s in (item if isinstance(item, list) else [item])]
    site_view = pd.DataFrame({"SITE/LOCATION": one_line(raw.set_index("slide_id").loc[ids, "SITE/LOCATION"])
                             .str[:45]}).join(X.loc[ids, ["site_group", "site_laterality", "site_lobe"]])
    out(site_view)
    lingula_ids = raw.loc[raw["SITE/LOCATION"].str.contains("lingul", case=False, na=False), "slide_id"]
    check(len(lingula_ids) == 2 and (X.loc[lingula_ids, "site_laterality"] == "left").all(),
          f"both lingula slides have laterality = left ({', '.join(lingula_ids)})")

    out("\nMarker values before -> after for corrected slides:")
    corr_ids = sorted(log["slide_id"].unique())
    before = structured.set_axis(raw["slide_id"]).loc[corr_ids]
    after = X.loc[corr_ids, [marker_feature_name(m) for m in PRIMARY_MARKERS]]
    out(pd.concat({"before (structured)": before, "after (X.csv)": after.set_axis(PRIMARY_MARKERS, axis=1)},
                  axis=1))

    section("7. CATEGORY DISTRIBUTIONS (overall and by class)")
    y_label = raw[TARGET].set_axis(X.index)
    out(X["age"].describe().round(1).to_frame().T)
    for col in X.columns.drop("age"):
        tab = pd.crosstab(X[col], y_label)
        tab["total"] = tab.sum(axis=1)
        out(f"\n--- {col} ---")
        out(tab.sort_values("total", ascending=False))

    section("8. MISSING VALUES")
    out("Engineered features, NaN count: " + str(X.isna().sum().to_dict()))
    rows = {}
    for m in PRIMARY_MARKERS:
        f = marker_feature_name(m)
        rows[f] = {"raw NaN (structured)": int(raw[m].isna().sum()),
                   "not_tested before corrections": int((structured[m] == "not_tested").sum()),
                   "not_tested after corrections": int((X[f] == "not_tested").sum())}
    out(pd.DataFrame(rows).T)
    check(X.isna().sum().sum() == 0, "no NaN left in the feature table (gaps are explicit categories)")

    # ================================================================ 4. quality flags
    section("9. QUALITY FLAGS (rows kept, labels unchanged)")
    used_values = pd.DataFrame({m: state_to_value(states[m]) for m in PRIMARY_MARKERS})
    flags = quality_flags(raw, used_values).set_axis(X.index)
    out(flags.drop(columns="n_flags").sum().rename("rows flagged"))
    for col, title in [("flag_label_marker_contradiction", "Label/marker contradiction"),
                       ("flag_non_lung_biopsy_site", "Non-lung biopsy site"),
                       ("flag_other_primary_cancer", "Other primary cancer documented")]:
        ids = flags.index[flags[col]]
        out(f"\n{title}:")
        out(pd.DataFrame({"label": y_label[ids],
                          "SITE/LOCATION": raw.set_index("slide_id").loc[ids, "SITE/LOCATION"],
                          "Diagnosis": one_line(raw.set_index("slide_id").loc[ids, "Diagnosis"]).str[:75]}))
    contra = set(flags.index[flags["flag_label_marker_contradiction"]])
    check(contra == {"IN Lungs-0028", "IN Lungs-0163"},
          "label/marker contradiction flag = exactly 0028 and 0163")
    check(len(X) == len(raw), f"no rows removed ({len(X)} of {len(raw)})")
    check((raw[TARGET].values == y_label.values).all(), "no labels changed")
    out(f"Rows with at least one flag: {(flags['n_flags'] > 0).sum()}")

    # ================================================================ 5. leakage checks
    section("10. LEAKAGE CHECKS")
    y = pd.DataFrame({"label": raw[TARGET].values,
                      "target": (raw[TARGET] == POSITIVE_CLASS).astype(int).values}, index=X.index)
    groups = pd.DataFrame({GROUP_COLUMN: raw[GROUP_COLUMN].values}, index=X.index)
    forbidden = {"slide_id", "case_id", "label", "target", "Diagnosis", "IHC", "Age/Sex",
                 "SITE/LOCATION", *MARKER_COLUMNS, *EXCLUDED_SPARSE_MARKERS}
    check(list(X.columns) == ALL_FEATURES, f"feature columns are exactly: {ALL_FEATURES}")
    check(not forbidden & set(X.columns), "no ID, target, Diagnosis, IHC, raw or CK7/CK20 column in X")
    pre = build_preprocessor()
    used_by_pipeline = {c for _, _, cols in pre.transformers for c in cols}
    check(used_by_pipeline == set(ALL_FEATURES) and pre.remainder == "drop",
          "pipeline reads only the 8 features; any other column is dropped")
    text_cols = X.select_dtypes(exclude="number")
    check(not text_cols.apply(lambda c: c.str.contains(r"adeno|squam", case=False)).any().any(),
          "no feature value contains the words 'adeno' or 'squamous'")
    check(X.index.equals(y.index) and X.index.equals(groups.index) and X.index.is_unique,
          "X, y and groups are aligned row-for-row by slide_id")
    check(groups[GROUP_COLUMN].nunique() == 309, "case_id kept separately (309 unique cases)")

    section("11. FIT-ON-TRAINING-ONLY CHECK")
    try:
        check_is_fitted(pre)
        fitted = True
    except NotFittedError:
        fitted = False
    check(not fitted, "preprocessor is NOT fitted here (median, scaling and categories are learned "
                      "later from training folds only)")
    out(pre)

    # ================================================================ 6. save
    section("12. SAVING OUTPUTS")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    PREPROCESSING_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    X.to_csv(PROCESSED_DIR / "X.csv")
    y.to_csv(PROCESSED_DIR / "y.csv")
    groups.to_csv(PROCESSED_DIR / "groups.csv")
    flags.to_csv(PROCESSED_DIR / "quality_flags.csv")
    log.to_csv(PREPROCESSING_REPORT_DIR / "correction_log.csv", index=False)
    audit.to_csv(PREPROCESSING_REPORT_DIR / "marker_correction_audit.csv", index=False)
    table, md = build_dictionary(X, raw)
    table.to_csv(PREPROCESSING_REPORT_DIR / "data_dictionary.csv", index=False)
    (PREPROCESSING_REPORT_DIR / "data_dictionary.md").write_text(md, encoding="utf-8")
    out(f"X: {X.shape}   y: {y.shape}   groups: {groups.shape}   flags: {flags.shape}")
    out(f"target counts: {y['target'].value_counts().to_dict()} (1 = {POSITIVE_CLASS})")

    check(load_raw().equals(raw_snapshot) and raw.equals(raw_snapshot),
          "raw CSV unchanged on disk and in memory")
    _RUN.save(PREPROCESSING_REPORT_DIR / "preprocessing_report.txt")


if __name__ == "__main__":
    main()

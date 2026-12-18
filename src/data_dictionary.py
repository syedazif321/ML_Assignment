"""Generate the data dictionary (final features + excluded columns) from the real data."""

import pandas as pd

from config import EXCLUDED_SPARSE_MARKERS, POSITIVE_CLASS
from feature_engineering import SITE_GROUP_DESCRIPTIONS
from preprocessing import ALL_FEATURES

_MARKER_RULE = ("positive / negative / not_tested. NaN is never 'negative'. Approved IHC-text "
                "corrections applied (see correction_log.csv). 'equivocal' is supported by the "
                "pipeline but no equivocal reading is approved, so it does not occur.")

FEATURE_INFO = {
    "age": ("numeric (years)", "Age/Sex",
            "Number before '/' in Age/Sex. Accepts '70 /M' and '63M'; ages outside 0-120 -> missing.",
            "Median of the TRAINING fold, then standard scaling"),
    "sex": ("categorical", "Age/Sex",
            "Letter after the age: M -> male, F -> female (case-insensitive).",
            "Missing -> 'unknown', then one-hot"),
    "site_group": ("categorical", "SITE/LOCATION",
                   "Keyword rules on lower-cased site text, first match wins (feature_engineering.py).",
                   "Missing site is already 'other_or_unknown'; one-hot"),
    "site_laterality": ("categorical", "SITE/LOCATION",
                        "'right' / 'left' if the site text names exactly one side; a lingula site "
                        "with no side is 'left' (lingula exists only in the left lung); "
                        "else 'unspecified'.",
                        "One-hot"),
    "site_lobe": ("categorical", "SITE/LOCATION",
                  "'upper' / 'middle' / 'lower' only when exactly one lobe is named in a lung or "
                  "airway site ('UL', 'apical' and 'lingula' count as upper); else 'unknown'.",
                  "One-hot"),
    "ttf1_status": ("categorical (marker)", "TTF1 + approved IHC-text corrections", _MARKER_RULE,
                    "Missing -> 'not_tested', then one-hot"),
    "napsin_a_status": ("categorical (marker)", "Napsin A + approved IHC-text corrections",
                        _MARKER_RULE, "Missing -> 'not_tested', then one-hot"),
    "p40_status": ("categorical (marker)", "p40 + approved IHC-text corrections", _MARKER_RULE,
                   "Missing -> 'not_tested', then one-hot"),
}

def excluded_columns(raw: pd.DataFrame) -> list[tuple[str, str, str]]:
    tested = {m: int(raw[m].notna().sum()) for m in EXCLUDED_SPARSE_MARKERS}
    return [
    ("slide_id", "Identifier", "Unique name per slide; a model could only memorise it. Kept as the row key."),
    ("case_id", "Identifier / grouping",
     "Patient case id. Not a feature, but saved in groups.csv for group-based splitting "
     "(cases 0518 and 0607 each have two slides)."),
    ("label", "Target", f"What we predict. Saved in y.csv; target = 1 for {POSITIVE_CLASS}."),
    ("Diagnosis", "Leakage",
     "The pathologist's conclusion; names the subtype in every row and the label was derived "
     "from it. Used only for audit flags."),
    ("IHC", "Raw free text",
     "Not a model input. Used only to audit/correct the structured marker columns."),
    ("Age/Sex", "Replaced", "Replaced by the engineered 'age' and 'sex' features."),
    ("SITE/LOCATION", "Replaced",
     "120 distinct values for 311 rows (too sparse). Replaced by 'site_group' and 'site_laterality'."),
    *[(m, "Too sparse",
       f"Only {n} of {len(raw)} slides tested; kept out of the primary feature set (decision 6).")
      for m, n in tested.items()],
    ("TTF1, Napsin A, p40 (raw)", "Replaced",
     "Replaced by the *_status features, which keep 'not_tested' as its own state."),
    ]


def build_dictionary(X: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    rows = []
    for col in ALL_FEATURES:
        dtype, source, rule, handling = FEATURE_INFO[col]
        if col == "age":
            values = f"{X[col].min():.0f}-{X[col].max():.0f} (median {X[col].median():.0f})"
        else:
            values = ", ".join(f"{k} ({v})" for k, v in X[col].value_counts().items())
        rows.append({"feature": col, "type": dtype, "source_column": source,
                     "rule": rule, "observed_values": values,
                     "missing": int(X[col].isna().sum()), "model_handling": handling})
    table = pd.DataFrame(rows)

    md = ["# Data dictionary (Stage 3)", "",
          f"Rows: {len(X)}  |  Features: {X.shape[1]}  |  "
          "Marker values: structured columns + **approved** IHC-text corrections only "
          "(reports/preprocessing/correction_log.csv)", "",
          "## Final features", "",
          "| Feature | Type | Source | Rule | Observed values (count) | Missing | Model handling |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['feature']}` | {r['type']} | {r['source_column']} | {r['rule']} | "
                  f"{r['observed_values']} | {r['missing']} | {r['model_handling']} |")
    md += ["", "### site_group categories", ""]
    md += [f"- `{k}`: {v}" for k, v in SITE_GROUP_DESCRIPTIONS.items()]
    md += ["", "## Target (y.csv)", "",
           "- `label`: original text (ADENO / SQUAMOUS)",
           f"- `target`: 1 = {POSITIVE_CLASS}, 0 = ADENO", "",
           "## Groups (groups.csv)", "",
           "- `case_id`: use with a group-aware splitter so both slides of one case "
           "stay on the same side of a split.", "",
           "## Excluded columns", "", "| Column | Reason | Detail |", "|---|---|---|"]
    md += [f"| `{c}` | {r} | {d} |" for c, r, d in excluded_columns(raw)]
    return table, "\n".join(md) + "\n"

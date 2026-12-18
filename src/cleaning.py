"""
Deterministic cleaning rules. Nothing here learns from the data, so it is safe to
run on the whole dataset before splitting. The raw DataFrame is never modified.
"""

import re

import pandas as pd

from config import TARGET
from ihc_parsing import mentions_any_target_marker

TEXT_COLUMNS = ["slide_id", "case_id", "label", "Age/Sex", "Diagnosis", "SITE/LOCATION", "IHC"]


def text_consistency_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Count whitespace / capitalisation / line-break issues per text column."""
    rows = []
    for col in TEXT_COLUMNS:
        s = raw[col].dropna().astype(str)
        rows.append({
            "column": col,
            "values": len(s),
            "leading/trailing spaces": int((s != s.str.strip()).sum()),
            "double spaces": int(s.str.contains(r"  ").sum()),
            "contains line breaks": int(s.str.contains("\n").sum()),
            "unique raw": s.nunique(),
            "unique after strip+lower": s.str.strip().str.lower().nunique(),
        })
    return pd.DataFrame(rows).set_index("column")


# ---------------------------------------------------------------- Age / Sex
_AGE_SEX = re.compile(r"^\s*(\d{1,3})\s*/?\s*([MmFf])\s*$")


def parse_age_sex(age_sex: pd.Series) -> pd.DataFrame:
    """
    Split "50/M" into age=50, sex="M". Also accepts "70 /M" and "63M" (seen in the data).
    Anything else becomes NaN (handled later by imputation), never a guess.
    """
    parts = age_sex.astype(str).str.extract(_AGE_SEX)
    age = pd.to_numeric(parts[0], errors="coerce")
    age = age.where(age.between(0, 120))          # impossible ages -> missing
    sex = parts[1].str.upper().map({"M": "male", "F": "female"})
    strict = age_sex.astype(str).str.fullmatch(r"\d+/[MF]")
    return pd.DataFrame({"age": age, "sex": sex, "age_sex_nonstandard": ~strict},
                        index=age_sex.index)


# ---------------------------------------------------------------- swapped columns
def detect_site_ihc_swap(raw: pd.DataFrame) -> pd.Series:
    """True where SITE/LOCATION holds marker results and IHC holds none (columns swapped)."""
    return raw["SITE/LOCATION"].apply(mentions_any_target_marker) & \
        ~raw["IHC"].apply(mentions_any_target_marker)


# ---------------------------------------------------------------- quality flags
# These use Diagnosis/IHC for AUDITING only. None of them is a model feature.
# \s+ (not a plain space) because the source text sometimes breaks lines mid-phrase,
# e.g. 0061: "Carcinoma Anal\nCanal".
# Biopsy taken outside the lung/chest: oral cavity, or a rib lesion.
_NON_LUNG_SITE = re.compile(r"buccal|alveolus|\brid\b|\brib\b")
# Another (non-lung) primary cancer documented in the Diagnosis.
_OTHER_PRIMARY = re.compile(
    r"rectal|rectum|breast|cervix|anal\s+canal|cricoid|lower\s+lip|oral\s+mucosa")
_MIXED = re.compile(r"adeno\s*-?\s*squamous")


def quality_flags(raw: pd.DataFrame, marker_values: pd.DataFrame) -> pd.DataFrame:
    """
    Flag questionable rows for review. Rows are NOT removed and labels are NOT changed.
    `marker_values` are the final 0/1/NaN marker values used for features.

    Label/marker contradiction = the textbook pattern of the OTHER class:
      adeno pattern    (TTF1+ or Napsin A+) and p40 not positive, but label SQUAMOUS
      squamous pattern p40+ and TTF1, Napsin A not positive,        but label ADENO
    """
    site = raw["SITE/LOCATION"].fillna("").str.lower()
    diag = raw["Diagnosis"].str.lower()
    ttf1, napsin, p40 = (marker_values[m] for m in ["TTF1", "Napsin A", "p40"])
    adeno_profile = ((ttf1 == 1) | (napsin == 1)) & (p40 != 1)
    squamous_profile = (p40 == 1) & (ttf1 != 1) & (napsin != 1)
    flags = pd.DataFrame({
        "flag_label_marker_contradiction":
            (adeno_profile & (raw[TARGET] == "SQUAMOUS")) |
            (squamous_profile & (raw[TARGET] == "ADENO")),
        "flag_non_lung_biopsy_site": site.str.contains(_NON_LUNG_SITE),
        "flag_other_primary_cancer": diag.str.contains(_OTHER_PRIMARY),
        "flag_all_three_markers_positive": (ttf1 == 1) & (napsin == 1) & (p40 == 1),
        "flag_mixed_histology_in_diagnosis": diag.str.contains(_MIXED),
        "flag_case_has_multiple_slides": raw["case_id"].duplicated(keep=False),
        "flag_site_ihc_swapped": detect_site_ihc_swap(raw),
    }, index=raw.index)
    flags["n_flags"] = flags.sum(axis=1)
    return flags


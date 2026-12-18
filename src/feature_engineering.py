"""
Build the human-readable feature table (before encoding/scaling).

Every rule here is fixed in advance and learns nothing from the data, so it can
run on the full dataset without leakage. Learned steps (imputation, scaling,
one-hot encoding) live in preprocessing.py and are fitted on training folds only.
"""

import re

import pandas as pd

from cleaning import detect_site_ihc_swap, parse_age_sex
from config import PRIMARY_MARKERS

# ---------------------------------------------------------------- site rules
# Rules are checked IN ORDER; the first match wins. Each group must stay large
# enough to learn from (see the counts in the preprocessing report).
SITE_GROUP_RULES = [
    ("other_or_unknown", r"buccal|alveolus|\brid\b|\brib\b"),
    ("pleura_or_lymph_node", r"pleura|pleaural|effusion|lymph|\bnode\b|mediastin|subcarinal"
                             r"|\beus\b|eus-|aorta"),
    ("airway_hilar", r"bronch|carina|trache|\bmsb\b|\bfob\b|hilar|hilum"),
    ("lung", r"lung|lobe|\bul\b|lingul|apical|mass|lesion|nodule|density|ct guided"),
]
SITE_GROUP_FALLBACK = "other_or_unknown"   # missing or unmatched site text

SITE_GROUP_DESCRIPTIONS = {
    "lung": "Lung tissue: a lobe, lung mass/lesion/nodule, CT-guided lung biopsy, or just 'lung'",
    "airway_hilar": "Central airway or hilum: bronchial/endobronchial/transbronchial biopsy, "
                    "carina, trachea, main bronchus, hilar mass",
    "pleura_or_lymph_node": "Pleura/pleural effusion, or lymph node/mediastinum (incl. EUS-guided). "
                            "Merged because each alone has only 10 slides; both are sites the "
                            "tumour has spread to rather than the primary lung tumour",
    "other_or_unknown": "Outside the chest (buccal mucosa, alveolus, rib lesion), SITE/LOCATION "
                        "missing, or unusable (swapped row 0594 while the swap is not approved). "
                        "Merged because each alone has 1-3 slides",
}


def site_group(site_text: pd.Series) -> pd.Series:
    s = site_text.fillna("").str.lower().str.strip()

    def classify(text: str) -> str:
        for group, rx in SITE_GROUP_RULES:
            if re.search(rx, text):
                return group
        return SITE_GROUP_FALLBACK

    return s.apply(classify)


def site_laterality(site_text: pd.Series) -> pd.Series:
    """
    'right' / 'left' when the text names exactly one side.
    The lingula exists only in the LEFT lung, so a lingula site without an explicit
    side is 'left' (the lingula is part of the left lung). Otherwise 'unspecified'.
    """
    s = site_text.fillna("").str.lower()
    right, left = s.str.contains(r"\bright\b"), s.str.contains(r"\bleft\b")
    lingula = s.str.contains(r"lingul")
    out = pd.Series("unspecified", index=site_text.index)   # also used if both sides appear
    out[right & ~left] = "right"
    out[left & ~right] = "left"
    out[lingula & ~right & ~left] = "left"
    return out


# A lobe is extracted only when the text names it. Anatomical equivalences:
#   "UL" = upper lobe; "apical" = apex of the upper lobe; lingula = part of the left upper lobe.
LOBE_RULES = {
    "upper": r"upper|\bul\b|apical|lingul",
    "middle": r"middle",
    "lower": r"lower",
}
LOBE_APPLIES_TO_GROUPS = {"lung", "airway_hilar"}   # e.g. "left lower alveolus" is the mouth


def site_lobe(site_text: pd.Series, groups: pd.Series) -> pd.Series:
    """upper / middle / lower when exactly one lobe is named in a lung/airway site, else unknown."""
    s = site_text.fillna("").str.lower()

    def classify(text: str, group: str) -> str:
        if group not in LOBE_APPLIES_TO_GROUPS:
            return "unknown"
        hits = [lobe for lobe, rx in LOBE_RULES.items() if re.search(rx, text)]
        return hits[0] if len(hits) == 1 else "unknown"

    return pd.Series([classify(t, g) for t, g in zip(s, groups)], index=site_text.index)


def site_text_for_features(raw: pd.DataFrame, approve_swap: bool) -> pd.Series:
    """
    SITE/LOCATION text used for the site features.
    For the swapped row, SITE/LOCATION holds marker results, not a location:
      approved swap -> read the location from the IHC column
      not approved  -> treat the site as missing (never interpret marker text as a site)
    """
    swapped = detect_site_ihc_swap(raw)
    replacement = raw["IHC"] if approve_swap else pd.Series(pd.NA, index=raw.index)
    return raw["SITE/LOCATION"].where(~swapped, replacement)


# ---------------------------------------------------------------- markers
def marker_feature_name(marker: str) -> str:
    return marker.lower().replace(" ", "_") + "_status"     # "Napsin A" -> "napsin_a_status"


def marker_states_from_structured(raw: pd.DataFrame) -> pd.DataFrame:
    """1 -> positive, 0 -> negative, NaN -> not_tested (never negative)."""
    return raw[PRIMARY_MARKERS].apply(
        lambda col: col.map({1.0: "positive", 0.0: "negative"}).fillna("not_tested"))


# ---------------------------------------------------------------- assemble
def build_feature_table(raw: pd.DataFrame, marker_states: pd.DataFrame,
                        approve_swap: bool) -> pd.DataFrame:
    """
    Human-readable features, one row per slide, indexed by slide_id.
    `marker_states` = structured states with approved corrections applied
    (marker_audit.apply_approved_corrections).
    """
    age_sex = parse_age_sex(raw["Age/Sex"])
    site_text = site_text_for_features(raw, approve_swap)
    groups = site_group(site_text)

    features = pd.DataFrame({
        "age": age_sex["age"],
        "sex": age_sex["sex"],
        "site_group": groups,
        "site_laterality": site_laterality(site_text),
        "site_lobe": site_lobe(site_text, groups),
        **{marker_feature_name(m): marker_states[m] for m in PRIMARY_MARKERS},
    }, index=raw.index)
    features.index = raw["slide_id"].rename("slide_id")
    return features

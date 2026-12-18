"""
Tests for Stage 3 cleaning and feature rules. IHC strings are copied from the real
dataset (slide id in the comment); expected values come from reading the text.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests -q
"""

import numpy as np
import pandas as pd
import pytest

from cleaning import parse_age_sex
from config import (APPLIED_CORRECTION_CATEGORIES, APPROVED_MARKER_CORRECTION_SLIDES,
                    PRIMARY_MARKERS)
from data_loading import load_raw
from feature_engineering import (marker_states_from_structured, site_group, site_laterality,
                                 site_lobe)
from marker_audit import apply_approved_corrections, build_marker_audit
from ihc_parsing import parse_ihc
from preprocessing import ALL_FEATURES, build_preprocessor

P, N, E, NM = "positive", "negative", "equivocal", "not_mentioned"


def statuses(text):
    return {m: r.status for m, r in parse_ihc(text).items()}


# ------------------------------------------------------------------ IHC parser
@pytest.mark.parametrize("text, expected", [
    # 0028: "TTF 1 –" with a space and an en-dash
    ("TTF 1 – Positive in lesional cells\nNapsin - Positive in lesional cells\n"
     "P40 – Negative in lesional cells",
     {"TTF1": P, "Napsin A": P, "p40": N}),
    # 0318: all three markers on ONE line
    ("TTF1 -  Positive in the lesional cells Napsin A  -  Positive in the lesional cells P40-  Negative",
     {"TTF1": P, "Napsin A": P, "p40": N}),
    # 0588: no separator at all
    ("TTF 1 Negative \nNapsin Negative \nP40 - Positive", {"TTF1": N, "Napsin A": N, "p40": P}),
    # 0611: "Napsin – A – Negative"
    ("TTF1 – Negative\nNapsin – A – Negative\nP40 – Positive", {"TTF1": N, "Napsin A": N, "p40": P}),
    # 0494: typo "Npasin"
    ("p40-Positive\nNpasin A-Negative\nTTF1-Negative", {"TTF1": N, "Napsin A": N, "p40": P}),
    # 0149: order p40, TTF1, Napsin (structured column disagrees with this text)
    ("P40- Diffuse strong nuclear positivity\nTTF1-Negative\nNapsin-Negative",
     {"TTF1": N, "Napsin A": N, "p40": P}),
    # 0338: positivity only in NORMAL tissue does not count
    ("TTF1- Positive in the lesional cells \nNapsin- Positive in  the lesional cells\n"
     "p40-Positive in the normal epithelim, negative in the lesional cells",
     {"TTF1": P, "Napsin A": P, "p40": N}),
    # 0371: p63 is NOT p40
    ("TTF1-Positive\nNapsin-Positive\np63-Positive in the some of the cells",
     {"TTF1": P, "Napsin A": P, "p40": NM}),
    # 0443: "Chromogranin a-Negative" must not leak into Napsin A
    ("TTF1-Strong nuclear positivity in lesional cells\nNapsin A-cytoplasmic granular positivity "
     "in lesional cells\np40-negative\nSynaptophysin-Negative\nChromogranin a-Negative",
     {"TTF1": P, "Napsin A": P, "p40": N}),
    # 0096: contradictory wording -> equivocal
    ("TTF 1 – Diffuse nuclear positive in tumour cells\nNapsin A – Patchy cytoplasmic positive in "
     "tumour cells\nP40 – Negative positive in tumour cells",
     {"TTF1": P, "Napsin A": P, "p40": E}),
    # 0321: Napsin not mentioned -> not_mentioned (never negative)
    ("P40-Positive in lesional cells\nTTF1-Negative", {"TTF1": N, "Napsin A": NM, "p40": P}),
])
def test_ihc_parser_matches_manual_reading(text, expected):
    got = statuses(text)
    assert {m: got[m] for m in expected} == expected


def test_no_ihc_text_is_no_report_not_negative():
    assert set(statuses(np.nan).values()) == {"no_report"}


# ------------------------------------------------------------------ Age / Sex
def test_age_sex_parsing_handles_real_variants():
    out = parse_age_sex(pd.Series(["50/M", "70 /M", "63M", "37/F", "garbage", "200/M"]))
    assert out["age"].tolist()[:4] == [50, 70, 63, 37]
    assert out["sex"].tolist()[:4] == ["male", "male", "male", "female"]
    assert pd.isna(out.loc[4, "age"]) and pd.isna(out.loc[4, "sex"])   # unparseable -> missing
    assert pd.isna(out.loc[5, "age"])                                    # impossible age -> missing


# ------------------------------------------------------------------ Site
@pytest.mark.parametrize("site, group, side", [
    ("Right upper lobe mass", "lung", "right"),
    ("Bronchial biopsy", "airway_hilar", "unspecified"),
    ("right lung, bronchial biopsy", "airway_hilar", "right"),     # airway rule wins over lung
    ("Left Massive pleaural effusion", "pleura_or_lymph_node", "left"),
    ("sub carinal lymph node", "pleura_or_lymph_node", "unspecified"),
    ("right buccal mucosa", "other_or_unknown", "right"),
    (np.nan, "other_or_unknown", "unspecified"),
    ("Lingular density", "lung", "left"),                          # lingula is in the LEFT lung
    ("CT Guided Biopsy from the Lingular Mass", "lung", "left"),
])
def test_site_rules(site, group, side):
    s = pd.Series([site])
    assert site_group(s).iloc[0] == group
    assert site_laterality(s).iloc[0] == side


@pytest.mark.parametrize("site, lobe", [
    ("Left Lung Lower Lobe", "lower"),
    ("Right upper lobe mass", "upper"),
    ("Right UL", "upper"),
    ("Left apical lung lesion", "upper"),
    ("Lingular density", "upper"),
    ("Middle lobe lung mass", "middle"),
    ("Right middle lobe bronchus", "middle"),     # airway site that names a lobe
    ("Right lung mass", "unknown"),               # no lobe named -> unknown, not a guess
    ("Bronchial biopsy", "unknown"),
    ("Left Lower Alveolus", "unknown"),           # mouth, not lung: 'lower' must not count
    ("right lower lymph node", "unknown"),        # lymph node, not a lobe
])
def test_site_lobe_only_when_supported(site, lobe):
    s = pd.Series([site])
    assert site_lobe(s, site_group(s)).iloc[0] == lobe


# ------------------------------------------------------------------ Approved corrections (real data)
def test_only_approved_corrections_are_applied():
    raw = load_raw()
    audit, _ = build_marker_audit(raw)
    states, log, audit = apply_approved_corrections(
        raw, audit, PRIMARY_MARKERS, APPROVED_MARKER_CORRECTION_SLIDES,
        APPLIED_CORRECTION_CATEGORIES)
    before = marker_states_from_structured(raw)
    changed_slides = set(raw.loc[(states != before).any(axis=1), "slide_id"])
    assert changed_slides <= set(APPROVED_MARKER_CORRECTION_SLIDES)
    assert len(log) == 25
    assert "equivocal" not in states.values
    # 0149: the text says Napsin negative and p40 positive
    row = states[raw["slide_id"] == "IN Lungs-0149"].iloc[0]
    assert (row["Napsin A"], row["p40"]) == ("negative", "positive")
    # 0195 has a clear p40 result in the text but was NOT approved -> unchanged
    assert states.loc[raw["slide_id"] == "IN Lungs-0195", "p40"].iloc[0] == "not_tested"


# ------------------------------------------------------------------ Markers
def test_missing_marker_becomes_not_tested_never_negative():
    raw = pd.DataFrame({"TTF1": [1.0, 0.0, np.nan], "Napsin A": [np.nan] * 3, "p40": [0.0] * 3})
    states = marker_states_from_structured(raw)
    assert states["TTF1"].tolist() == ["positive", "negative", "not_tested"]
    assert (states["Napsin A"] == "not_tested").all()


# ------------------------------------------------------------------ Pipeline
def _toy_frame():
    """Hand-made rows (NOT the real dataset) to check the transformer mechanics."""
    return pd.DataFrame({
        "age": [50, 60, np.nan, 70],
        "sex": ["male", "female", "male", None],
        "site_group": ["lung", "airway_hilar", "lung", "lung"],
        "site_laterality": ["left", "right", "unspecified", "left"],
        "site_lobe": ["upper", "unknown", "lower", "upper"],
        "ttf1_status": ["positive", "negative", "not_tested", None],
        "napsin_a_status": ["positive", "negative", "not_tested", "equivocal"],
        "p40_status": ["negative", "positive", "not_tested", "not_tested"],
    })[ALL_FEATURES]


def test_preprocessor_imputes_with_training_median_and_handles_unknowns():
    pre = build_preprocessor()
    Xt = pre.fit_transform(_toy_frame())
    names = list(pre.get_feature_names_out())
    assert not np.isnan(Xt).any()
    # median of the TRAINING ages (50, 60, 70) is 60 -> after scaling that row equals 0
    assert Xt[2, names.index("numeric__age")] == pytest.approx(0.0)
    # missing sex becomes its own "unknown" column, not "male"
    assert "categorical__sex_unknown" in names
    # an unseen category at prediction time does not crash (all zeros for that feature)
    new = _toy_frame().iloc[[0]].assign(site_group="never_seen_before")
    row = pre.transform(new)[0]
    site_cols = [i for i, n in enumerate(names) if n.startswith("categorical__site_group_")]
    assert row[site_cols].sum() == 0


def test_preprocessor_drops_non_feature_columns():
    X = _toy_frame().assign(Diagnosis="leaky text", case_id="IN Lungs-0001")
    names = build_preprocessor().fit(X).get_feature_names_out()
    assert not any("Diagnosis" in n or "case_id" in n for n in names)

"""
Compare the structured marker columns with what the IHC text says, and PROPOSE
corrections. Proposals are recorded with evidence; nothing is applied here.

Audit categories (one per row x marker where something differs):
    untransferred      column empty, text gives a clear result
    conflict           column and text both clear, but they disagree
    text_equivocal     text wording is unclear/mixed -> proposed state "equivocal"
    unsupported        column has a value, but the text never mentions the marker
"""

import numpy as np
import pandas as pd

from cleaning import detect_site_ihc_swap
from config import MARKER_COLUMNS
from ihc_parsing import EQUIVOCAL, NEGATIVE, NOT_MENTIONED, POSITIVE, parse_ihc

_VALUE_TO_STATE = {1.0: "positive", 0.0: "negative"}


def ihc_text_with_swap_fix(raw: pd.DataFrame) -> pd.Series:
    """IHC text to parse. For the swapped row, the results are in SITE/LOCATION."""
    swapped = detect_site_ihc_swap(raw)
    return raw["IHC"].where(~swapped, raw["SITE/LOCATION"])


def _state_from_structured(value: float) -> str:
    return "not_tested" if pd.isna(value) else _VALUE_TO_STATE[value]


def build_marker_audit(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns
        audit      one row per (slide, marker) needing review
        proposed   proposed marker STATE per slide (positive/negative/equivocal/not_tested)
    """
    texts = ihc_text_with_swap_fix(raw)
    swapped = detect_site_ihc_swap(raw)
    audit_rows = []
    proposed = pd.DataFrame(index=raw.index, columns=MARKER_COLUMNS, dtype=object)

    for idx, text in texts.items():
        readings = parse_ihc(text)
        in_report = ", ".join(k for k, v in readings.items() if v.status != NOT_MENTIONED
                              and v.status != "no_report")
        for m in MARKER_COLUMNS:
            original = raw.at[idx, m]
            original_state = _state_from_structured(original)
            r = readings[m]

            if r.status in (POSITIVE, NEGATIVE):
                new_state = r.status
                if pd.isna(original):
                    category = "untransferred"
                elif original_state != r.status:
                    category = "conflict"
                else:
                    category = None                           # agree
            elif r.status == EQUIVOCAL:
                new_state, category = "equivocal", "text_equivocal"
            elif r.status == NOT_MENTIONED and not pd.isna(original):
                new_state, category = "not_tested", "unsupported"
            else:                                             # NOT_MENTIONED/NO_REPORT and empty
                new_state, category = "not_tested", None

            proposed.at[idx, m] = new_state
            if category:
                audit_rows.append({
                    "slide_id": raw.at[idx, "slide_id"],
                    "label": raw.at[idx, "label"],
                    "marker": m,
                    "category": category,
                    "original_value": original,
                    "original_state": original_state,
                    "proposed_state": new_state,
                    "text_reading": r.status,
                    "evidence": r.evidence or "(marker not mentioned in IHC text)",
                    "note": r.note,
                    "target_markers_in_report": in_report or "(none)",
                    "text_source": "SITE/LOCATION (swapped row)" if swapped[idx] else "IHC",
                    "ihc_text": " / ".join(str(text).split("\n")) if isinstance(text, str) else "",
                })

    audit = pd.DataFrame(audit_rows)
    if not audit.empty:
        audit = audit.sort_values(["category", "slide_id", "marker"]).reset_index(drop=True)
    return audit, proposed


def agreement_summary(raw: pd.DataFrame, proposed: pd.DataFrame) -> pd.DataFrame:
    """Per marker: how often the structured column and the text-based state agree."""
    rows = {}
    for m in MARKER_COLUMNS:
        orig = raw[m].apply(_state_from_structured)
        both_clear = orig.isin(["positive", "negative"]) & proposed[m].isin(["positive", "negative"])
        rows[m] = {
            "both clear": int(both_clear.sum()),
            "agree": int((both_clear & (orig == proposed[m])).sum()),
            "agreement %": round((orig[both_clear] == proposed[m][both_clear]).mean() * 100, 1)
            if both_clear.any() else np.nan,
        }
    return pd.DataFrame(rows).T


def state_to_value(state: pd.Series) -> pd.Series:
    """positive->1, negative->0, anything else->NaN (used only for quality flags)."""
    return state.map({"positive": 1.0, "negative": 0.0})


def _reason(item: pd.Series) -> str:
    if item["category"] == "untransferred":
        return f"Structured column empty; IHC report states '{item['evidence']}'"
    if item["category"] == "conflict":
        return (f"Structured value {item['original_value']:.0f} contradicts IHC report, "
                f"which states '{item['evidence']}'")
    return ("IHC report does not mention this marker (it reports only: "
            f"{item['target_markers_in_report']}); structured value has no source support")


def apply_approved_corrections(raw: pd.DataFrame, audit: pd.DataFrame, markers: list[str],
                               approved_slides: list[str], categories: list[str]
                               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Start from the structured marker columns and change ONLY approved audit items.

    Returns
        states   final marker states (positive/negative/not_tested) for `markers`
        log      correction log: one row per value actually changed
        audit    the audit with a `decision` column (applied / not approved)
    """
    states = raw[markers].apply(lambda c: c.map(_VALUE_TO_STATE).fillna("not_tested"))
    slide_to_idx = pd.Series(raw.index, index=raw["slide_id"])

    approved = (audit["slide_id"].isin(approved_slides) & audit["marker"].isin(markers)
                & audit["category"].isin(categories)
                & audit["proposed_state"].isin(["positive", "negative", "not_tested"]))
    audit = audit.assign(decision=np.where(approved, "approved - applied", "not approved - pending"))

    log_rows = []
    for _, item in audit[approved].iterrows():
        idx = slide_to_idx[item["slide_id"]]
        states.at[idx, item["marker"]] = item["proposed_state"]
        log_rows.append({
            "slide_id": item["slide_id"], "label": item["label"], "marker": item["marker"],
            "correction_type": item["category"],
            "original_value": item["original_value"],
            "original_state": item["original_state"],
            "corrected_state": item["proposed_state"],
            "corrected_value": {"positive": 1.0, "negative": 0.0}.get(item["proposed_state"], np.nan),
            "reason": _reason(item),
            "evidence": item["evidence"],
            "ihc_text": item["ihc_text"],
        })
    return states, pd.DataFrame(log_rows), audit

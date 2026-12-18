"""
Read marker results out of the free-text IHC reports (read-only; used for auditing).

For each marker the parser returns one of:
    positive / negative   the report states it clearly
    equivocal             mentioned, but wording is mixed, contradictory or unclear
    not_mentioned         a report exists but does not mention this marker
    no_report             there is no IHC text at all
A marker that is not mentioned is NEVER turned into "negative".
"""

import re
from dataclasses import dataclass

POSITIVE, NEGATIVE, EQUIVOCAL = "positive", "negative", "equivocal"
NOT_MENTIONED, NO_REPORT = "not_mentioned", "no_report"

# Patterns run on lower-case text where en/em dashes and ':' became '-'.
# They allow spacing/typo variants seen in the data: "TTF 1", "CK 7", "Npasin", "Napsin - A".
TARGET_MARKERS = {
    "CK7": r"\bck\s*-?\s*7\b",
    "CK20": r"\bck\s*-?\s*20\b",
    "TTF1": r"\bttf\s*-?\s*1\b",
    "Napsin A": r"\bn(?:apsin|pasin)\b(?:\s*-?\s*a\b)?",
    "p40": r"\bp\s*40\b",
}
# Other markers found in the reports. Recognising them stops their result being
# credited to the previous marker, and stops look-alikes (p63 vs p40,
# CK5/6 or Pan-CK vs CK7) being confused.
OTHER_MARKERS = [
    r"\bp\s*63\b", r"\bp\s*16\b", r"\bck\s*5\s*/\s*6\b", r"\bpan\s*-?\s*ck\b",
    r"\bpancytokeratin\b", r"\balk\b", r"\bpd\s*-?\s*l\s*1\b", r"\bcd\s*34\b",
    r"\bcd\s*68\b", r"\berg\b", r"\bcalretinin\b", r"\bsynaptophysin\b",
    r"\bchromogranin\b", r"\bvimentin\b", r"\bwt\s*1\b", r"\bgata\s*3\b",
    r"\bcdx\s*2\b", r"\bsatb\s*2\b", r"\bbraf\b",
]

_POS = re.compile(r"\bpos[it]")       # positive, positivity, Postive, positovity
_NEG = re.compile(r"\bneg")           # negative, Negatve, Negtaive
_NON_SPECIFIC = re.compile(r"non\s*-?\s*specific")
_NON_TUMOUR = re.compile(r"normal|vessel|macrophage")
_CLAUSE_SPLIT = re.compile(r"[,.;\n]|\bbut\b")


@dataclass(frozen=True)
class MarkerReading:
    status: str
    evidence: str = ""   # the words after the marker name that the decision used
    note: str = ""       # why a reading is equivocal


def _normalise(text: str) -> str:
    return re.sub(r"[\u2013\u2014:]", "-", text.lower())


def mentions_any_target_marker(text) -> bool:
    return isinstance(text, str) and any(
        re.search(p, _normalise(text)) for p in TARGET_MARKERS.values())


def _classify(segment: str) -> MarkerReading:
    evidence = " ".join(segment.split()).strip(" -")
    if _NON_SPECIFIC.search(segment):
        return MarkerReading(EQUIVOCAL, evidence, "non-specific staining")
    # Drop clauses about non-tumour tissue, e.g. "positive in the normal epithelium".
    tumour = " ".join(c for c in _CLAUSE_SPLIT.split(segment) if not _NON_TUMOUR.search(c))
    pos, neg = bool(_POS.search(tumour)), bool(_NEG.search(tumour))
    if pos and neg:
        return MarkerReading(EQUIVOCAL, evidence, "both positive and negative wording")
    if pos:
        return MarkerReading(POSITIVE, evidence)
    if neg:
        return MarkerReading(NEGATIVE, evidence)
    return MarkerReading(EQUIVOCAL, evidence, "no positive/negative word")


def parse_ihc(text) -> dict[str, MarkerReading]:
    """Return one MarkerReading per target marker for a single IHC report."""
    if not isinstance(text, str) or not text.strip():
        return {m: MarkerReading(NO_REPORT) for m in TARGET_MARKERS}
    norm = _normalise(text)

    # 1. Find every marker name (target or other) and where it starts/ends.
    hits = [(m.start(), m.end(), name)
            for name, rx in TARGET_MARKERS.items() for m in re.finditer(rx, norm)]
    hits += [(m.start(), m.end(), None) for rx in OTHER_MARKERS for m in re.finditer(rx, norm)]
    hits.sort()

    # 2. A marker's result is the text between its name and the next marker name.
    found: dict[str, list[MarkerReading]] = {}
    for i, (_, end, name) in enumerate(hits):
        if name:
            stop = hits[i + 1][0] if i + 1 < len(hits) else len(norm)
            found.setdefault(name, []).append(_classify(norm[end:stop]))

    # 3. One reading per marker; repeated mentions that disagree become equivocal.
    result = {}
    for name in TARGET_MARKERS:
        readings = found.get(name, [])
        if not readings:
            result[name] = MarkerReading(NOT_MENTIONED)
        elif len({r.status for r in readings}) == 1:
            result[name] = readings[0]
        else:
            result[name] = MarkerReading(EQUIVOCAL, " | ".join(r.evidence for r in readings),
                                         "mentioned twice with different results")
    return result

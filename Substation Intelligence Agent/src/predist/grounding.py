"""Check an answer against the tool results it was based on (designed in notebook 08).

The system prompt asks the LLM to take every number and record_id from a tool result. This module CHECKS it:

* every fault record id in the answer (e.g. m1_e47) must appear in a tool result;
* every number in the answer must match a number in the tool results, allowing for rounding
  (65.9 -> "66"), percentages (0.429 -> "43%") and thousands separators;
* evidence tags like [T2] must point to a tool call that happened.

Numbers that are part of names or dates (M1-28, 2020-01-13, [T1], m1_e47) are not treated as claims.
A number the LLM *calculated* (e.g. "about 4 days" from 101 hours) cannot be found and is reported as
"not found in tool results" - shown to the user as unverified, not as wrong.
"""
import json
import re

RECORD_RE = re.compile(r"\bm[12]_e\d+\b", re.IGNORECASE)
TAG_RE = re.compile(r"\[(?:chart:)?T(\d+)\]")          # evidence citations [T2] and chart placements [chart:T2]
STRIP_PATTERNS = [
    RECORD_RE,
    TAG_RE,
    re.compile(r"\bM\s?\d+\s?[-–]\s?\d+\b", re.IGNORECASE),                     # substation names M1-28 (and M3-5)
    re.compile(r"\b(?:manufacturer|substation)\s+\d+\b", re.IGNORECASE),
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b"),          # ISO dates / times
    re.compile(r"\b\d{1,2}:\d{2}\b"),                                              # clock times
    re.compile(r"\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(?:\s+\d{4})?\b", re.IGNORECASE),
    re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b", re.IGNORECASE),
    re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4}\b", re.IGNORECASE),
    re.compile(r"\b(?:19|20)\d{2}\b"),                                             # years
    re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE),                          # ordinals "90th percentile"
    re.compile(r"^\s*\d+[.)]\s", re.MULTILINE),                                    # list numbering "1. "
]
NUMBER_RE = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.])-?\d+(?:\.\d+)?%?")


def _walk_numbers(obj, out: list):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _walk_numbers(v, out)


def evidence_facts(evidence: list) -> dict:
    """Numbers and record ids available in the tool results (charts excluded - the LLM never saw them)."""
    visible = [{k: v for k, v in e.items() if k != "chart"} for e in evidence]
    text = json.dumps(visible, ensure_ascii=False, default=str)
    numbers = []
    _walk_numbers(visible, numbers)
    return {"records": {r.lower() for r in RECORD_RE.findall(text)},
            "numbers": numbers, "ids": {e.get("id") for e in evidence}}


def answer_claims(answer: str) -> dict:
    records = sorted({r.lower() for r in RECORD_RE.findall(answer)})
    tags = sorted({f"T{t}" for t in TAG_RE.findall(answer)})
    text = answer
    for pat in STRIP_PATTERNS:
        text = pat.sub(" ", text)
    numbers = [m.group(0) for m in NUMBER_RE.finditer(text)]
    return {"records": records, "tags": tags, "numbers": numbers}


def _supported(token: str, evidence_numbers: list) -> bool:
    is_pct = token.endswith("%")
    raw = token.rstrip("%").replace(",", "")
    value = float(raw)
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for v in evidence_numbers:
        if abs(v - value) <= tol or abs(abs(v) - abs(value)) <= tol:        # direct, rounded, or sign-less ("-2.3" as "2.3 below")
            return True
        if is_pct and abs(v * 100 - value) <= tol:                          # 0.429 -> 43%
            return True
        if not is_pct and 0 < abs(v) <= 1 and abs(v * 100 - value) <= tol and decimals == 0:
            return True                                                     # "43 percent" written without %
    return False


def check_answer(answer: str, evidence: list) -> dict:
    facts = evidence_facts(evidence)
    claims = answer_claims(answer)
    bad_numbers = [n for n in claims["numbers"] if not _supported(n, facts["numbers"])]
    bad_records = [r for r in claims["records"] if r not in facts["records"]]
    bad_tags = [t for t in claims["tags"] if t not in facts["ids"]]
    n_claims = len(claims["numbers"]) + len(claims["records"])
    if bad_numbers or bad_records or bad_tags:
        status = "unverified"
    elif n_claims == 0:
        status = "no factual claims"
    else:
        status = "verified"
    return {"status": status, "numbers_checked": len(claims["numbers"]), "records_checked": len(claims["records"]),
            "unsupported_numbers": bad_numbers, "unsupported_records": bad_records, "unknown_evidence_tags": bad_tags}

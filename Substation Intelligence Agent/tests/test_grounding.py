"""The answer check: every number and record id in an answer must come from a tool result."""
from predist.grounding import answer_claims, check_answer

EVIDENCE = [{"id": "T1", "tool": "score_anomaly", "ok": True,
             "result": {"peak_score": 65.9, "detection_rate": 0.429, "hours": 1376, "record": "m1_e47"},
             "source": {"records": ["m1_e47"]},
             "chart": {"scores": [999.0]}}]           # charts are not shown to the LLM, so they are not evidence


def test_supported_answer_is_verified():
    v = check_answer("Peak score 65.9 [T1], about 66, 43% of faults detected, 1,376 hours [m1_e47].", EVIDENCE)
    assert v["status"] == "verified"
    assert v["numbers_checked"] == 4 and v["records_checked"] == 1


def test_invented_number_is_flagged():
    v = check_answer("Peak score 72.4 [T1].", EVIDENCE)
    assert v["status"] == "unverified" and v["unsupported_numbers"] == ["72.4"]


def test_number_only_in_chart_is_flagged():
    assert check_answer("The score reached 999 [T1].", EVIDENCE)["status"] == "unverified"


def test_invented_record_and_unknown_evidence_id_are_flagged():
    v = check_answer("A similar case is m2_e99 [T5].", EVIDENCE)
    assert v["unsupported_records"] == ["m2_e99"]
    assert v["unknown_evidence_tags"] == ["T5"]


def test_chart_tag_must_point_to_a_real_tool_call():
    assert check_answer("Peak 65.9 [T1]\n\n[chart:T1]", EVIDENCE)["status"] == "verified"
    assert check_answer("Peak 65.9 [T1]\n\n[chart:T3]", EVIDENCE)["unknown_evidence_tags"] == ["T3"]


def test_names_dates_years_and_ordinals_are_not_claims():
    text = ("At M1-28 (manufacturer 1, substation 28) on 2020-01-13 10:55, 13 Jan 2020 and January 9th, "
            "the 90th percentile was 65.9 [T1]. In 2019:\n1. first item")
    assert answer_claims(text)["numbers"] == ["65.9"]


def test_refusal_has_no_factual_claims():
    assert check_answer("I can only answer questions about the PreDist substations.", [])["status"] == "no factual claims"


def test_unknown_substation_name_in_a_refusal_is_not_a_claim():
    # "M3-5" does not exist; the 5 in its name must not be read as an unsupported number (amber badge)
    text = "There is no substation M3-5 in the dataset; it only has manufacturers M1 and M2."
    assert check_answer(text, [])["status"] == "no factual claims"

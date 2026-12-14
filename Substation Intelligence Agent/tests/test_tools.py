"""The 8 tools: results, provenance, and helpful errors instead of crashes.

Facts asserted here (93 substations, 12 leakages, ...) are properties of the PreDist dataset v2.
"""
import pytest

from conftest import needs_timeseries


def ok(env):
    assert env["ok"], env.get("error")
    return env["result"]


def test_every_tool_is_registered_with_a_description_and_schema(toolbox):
    names = {s["name"] for s in toolbox.specs}
    assert names == {"list_substations", "get_substation_info", "get_signal_summary", "score_anomaly",
                     "get_detector_performance", "get_fault_history", "get_fault_record", "search_fault_records"}
    for s in toolbox.specs:
        assert len(s["description"]) > 50 and s["parameters"]["type"] == "object"


def test_list_substations(toolbox):
    env = toolbox.call("list_substations", {})
    r = ok(env)
    assert r["count"] == 93
    assert {str(k): v for k, v in r["by_manufacturer"].items()} == {"1": 35, "2": 58}
    assert r["fault_records_total"] == 73
    assert env["source"]["data"] and env["source"]["method"]          # provenance on every result
    assert env["chart"]["type"] == "bar"


def test_fault_history_counts_and_chart(toolbox):
    env = toolbox.call("get_fault_history", {"problem": "leakage"})
    r = ok(env)
    assert r["count"] == 12 and r["by_cause"]["Leakage"] == 10
    assert sorted(env["source"]["records"]) == sorted(x["record_id"] for x in r["records"])
    assert env["chart"]["title"].startswith("Recorded causes")


def test_fault_record(toolbox):
    r = ok(toolbox.call("get_fault_record", {"record_id": "m1_e47"}))
    assert r["substation"] == "M1-28" and r["problem"] == "no heat"


def test_substation_info_separates_fault_reports_from_the_maintenance_log(toolbox):
    # the model once reported M1-28's 3 maintenance-log "fault" lines as 3 faults; it has 1 fault report
    r = ok(toolbox.call("get_substation_info", {"manufacturer": 1, "substation_id": 28}))
    assert r["fault_record_count"] == 1 == len(r["fault_records"])
    assert "recorded_events_by_type" not in r and "maintenance_log_entries_by_type" in r


def test_detector_performance(toolbox):
    r = ok(toolbox.call("get_detector_performance", {}))
    assert 0 < r["detection_rate"] < 1 and 0 < r["false_alarm_rate"] < 1
    assert "leakage" in r["detected_by_problem"]


@pytest.mark.parametrize("name, args, hint_contains", [
    ("get_substation_info", {"manufacturer": 1, "substation_id": 99}, "manufacturer 1 has substations"),
    ("get_fault_record", {"record_id": "m2_e999"}, "m1_e47"),
    ("get_fault_history", {"problem": "flood"}, "choose from"),
    ("score_anomaly", {"manufacturer": 1, "substation_id": 28, "days": 30}, "1 to 14"),
    ("list_substations", {"configuration_type": "nuclear"}, "choose from"),
    ("get_fault_record", {"wrong_argument": 1}, "expected arguments"),
])
def test_bad_input_returns_an_error_with_a_hint(toolbox, name, args, hint_contains):
    env = toolbox.call(name, args)
    assert env["ok"] is False and env["error"]
    assert hint_contains in env["hint"]


def test_unknown_tool(toolbox):
    env = toolbox.call("delete_everything", {})
    assert env["ok"] is False and "available tools" in env["hint"]


def test_search_falls_back_to_keyword_search_without_an_api_key(toolbox):
    env = toolbox.call("search_fault_records",
                       {"query": "heat exchanger leakage external, tightened the screw connections"})
    r = ok(env)
    assert "keyword" in env["source"]["method"]
    assert r["status"] == "ok" and r["results"][0]["record_id"] == "m1_e45"


@needs_timeseries
def test_signal_summary(toolbox):
    env = toolbox.call("get_signal_summary", {"manufacturer": 2, "substation_id": 10, "start": "2018-12-01",
                                              "end": "2019-01-01", "signals": ["primary_return_temperature"]})
    stats = ok(env)["signals"]["primary_return_temperature"]
    assert stats["mean"] == pytest.approx(61.85, abs=0.01) and stats["unit"] == "°C"
    assert env["chart"]["type"] == "line_signals"


@needs_timeseries
def test_signal_summary_rejects_a_window_outside_the_data(toolbox):
    env = toolbox.call("get_signal_summary", {"manufacturer": 2, "substation_id": 10,
                                              "start": "2030-01-01", "end": "2030-02-01"})
    assert env["ok"] is False and "data available from" in env["hint"]


@needs_timeseries
def test_score_anomaly_finds_the_m1_28_pump_failure_and_reuses_the_result(toolbox):
    args = {"manufacturer": 1, "substation_id": 28, "end": "2020-01-13"}
    env = toolbox.call("score_anomaly", args)
    r = ok(env)
    assert r["alarm"] is True and r["peak_score"] > r["threshold"]
    assert [f["record_id"] for f in r["known_fault_records_within_14_days"]] == ["m1_e47"]
    assert "detection_rate" in env["source"]["reliability"]           # reliability travels with every score
    assert toolbox.call("score_anomaly", args)["source"]["cached"] is True

"""The fixed menu of tools the agent can call (designed in notebook 07).

Every tool returns the same envelope, so the agent and the app can treat them alike:

    {"tool": name, "ok": True,  "result": {...}, "source": {...}, "chart": {...}?}
    {"tool": name, "ok": False, "error": "...", "hint": "...", "source": {...}}

* result - what the LLM needs to answer: small, already summarised.
* source - where it came from: tool, arguments, data files, method, record_ids, reliability. Shown in the app's
           "Sources" panel and used to check that every number / record_id in an answer exists in a tool result.
* chart  - time series for plotting. The agent removes it before sending the result to the LLM (saves tokens);
           the app draws it.

Bad input (unknown substation, date outside the data) is returned as ok=False with a hint, not raised, so the
agent can correct itself instead of crashing. Expensive, deterministic tools are cached by their arguments.
"""
import copy
import functools
import inspect
import json
import os
import time
from collections import OrderedDict
from types import SimpleNamespace

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")    # silences a harmless joblib warning on Windows

import numpy as np
import pandas as pd

from .data import MODEL_DIR, PROC, load_reference, load_station, ts_file
from .features import split_case
from . import model as M

TOOLS: dict = {}                        # name -> tool function (filled by @tool)
_CACHE: OrderedDict = OrderedDict()
CACHE_SIZE = 256
MIN_CLEAN_TRAIN_DAYS = 14               # same rule as notebook 04
MAX_SUMMARY_DAYS = 366

# friendly signal name -> (column, unit, description)
SIGNALS = {
    "outdoor_temperature": ("outdoor_temperature", "°C", "outdoor temperature"),
    "heat_power": ("p_net_meter_heat_power", "kW", "heat power drawn from the network"),
    "flow": ("p_net_meter_flow", "l/h", "primary flow"),
    "primary_supply_temperature": ("p_net_supply_temperature", "°C", "network supply temperature"),
    "primary_return_temperature": ("p_net_return_temperature", "°C", "network return temperature"),
    "heating_supply_temperature": ("s_hc1_supply_temperature", "°C", "heating circuit 1 supply temperature"),
    "heating_setpoint": ("s_hc1_supply_temperature_setpoint", "°C", "heating circuit 1 supply setpoint"),
    "hot_water_supply_temperature": ("s_dhw_supply_temperature", "°C", "hot-water circuit supply temperature"),
    "hot_water_setpoint": ("s_dhw_supply_temperature_setpoint", "°C", "hot-water circuit supply setpoint"),
    "hot_water_storage_temperature": ("s_dhw_upper_storage_temperature", "°C", "hot-water storage, upper"),
}
DEFAULT_SIGNALS = ["outdoor_temperature", "heat_power", "primary_return_temperature",
                   "heating_supply_temperature", "heating_setpoint"]
DETECTOR_SIGNAL_NAMES = {"y_heat_power": "heat power vs expected",
                         "y_return_temp": "primary return temperature vs expected",
                         "r_hc1_tracking_error": "heating supply minus setpoint",
                         "r_dhw_tracking_error": "hot-water supply minus setpoint"}


class ToolInputError(ValueError):
    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


# ---------------------------------------------------------------- helpers
def to_jsonable(v):
    """Recursively convert numpy / pandas values to plain JSON types (NaN -> None)."""
    if isinstance(v, dict):
        return {str(k): to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return None if pd.isna(v) else pd.Timestamp(v).isoformat()
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if v is pd.NaT:
        return None
    return v


def tool(cache: bool = False):
    """Register a tool: adds the envelope, error handling, argument echo, timing and (optional) caching.

    The wrapped function returns (result, source, chart_or_None).
    """
    def deco(fn):
        sig = inspect.signature(fn)
        name = fn.__name__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                bound = sig.bind(*args, **kwargs)
            except TypeError as err:
                return {"tool": name, "ok": False, "error": str(err),
                        "hint": f"expected arguments: {list(sig.parameters)}", "source": {"tool": name}}
            bound.apply_defaults()
            arguments = to_jsonable(dict(bound.arguments))
            key = (name, json.dumps(arguments, sort_keys=True, default=str))
            if cache and key in _CACHE:
                _CACHE.move_to_end(key)
                out = copy.deepcopy(_CACHE[key])
                out["source"]["cached"] = True
                return out
            t0 = time.perf_counter()
            try:
                result, source, chart = fn(*bound.args, **bound.kwargs)
                out = {"tool": name, "ok": True, "result": result,
                       "source": {"tool": name, "arguments": arguments, **source, "cached": False}}
                if chart is not None:
                    out["chart"] = chart
            except ToolInputError as err:
                out = {"tool": name, "ok": False, "error": str(err), "hint": err.hint,
                       "source": {"tool": name, "arguments": arguments}}
            except Exception as err:                     # never crash the agent; report what happened
                out = {"tool": name, "ok": False, "error": f"internal error: {type(err).__name__}: {err}",
                       "hint": "this is a bug or a data problem, not a wrong question", "source": {"tool": name, "arguments": arguments}}
            out["source"]["runtime_s"] = round(time.perf_counter() - t0, 3)
            out = to_jsonable(out)
            if cache and out["ok"]:
                _CACHE[key] = copy.deepcopy(out)
                if len(_CACHE) > CACHE_SIZE:
                    _CACHE.popitem(last=False)
            return out

        wrapper.__signature__ = sig.replace(return_annotation=dict)   # callers get the envelope, not the tuple
        TOOLS[name] = wrapper
        return wrapper
    return deco


def clear_cache():
    _CACHE.clear()


@functools.lru_cache(maxsize=None)
def _coverage() -> pd.DataFrame:
    return pd.read_parquet(PROC / "metadata" / "coverage.parquet")


@functools.lru_cache(maxsize=None)
def _detector_config() -> dict:
    path = MODEL_DIR / "detector_config.json"
    if not path.exists():
        raise ToolInputError("detector_config.json not found", "run notebook 05 with SAVE = True")
    return json.loads(path.read_text())


def _rel(path) -> str:
    return path.relative_to(PROC.parent.parent).as_posix()


def _check_station(manufacturer, substation_id) -> pd.Series:
    cov = _coverage()
    row = cov[(cov.manufacturer == manufacturer) & (cov.substation_id == substation_id)]
    if row.empty:
        ids = sorted(cov.loc[cov.manufacturer == manufacturer, "substation_id"].tolist())
        hint = (f"manufacturer {manufacturer} has substations {ids}" if ids
                else "manufacturer must be 1 or 2")
        raise ToolInputError(f"no time-series data for substation M{manufacturer}-{substation_id}", hint)
    return row.iloc[0]


def _parse_time(value, name: str):
    if value is None or value == "":
        return None
    try:
        return pd.Timestamp(value)
    except (ValueError, TypeError):
        raise ToolInputError(f"{name}={value!r} is not a date", "use ISO format, e.g. 2018-01-15 or 2018-01-15 06:00")


def _station_label(m, s) -> str:
    return f"M{m}-{s}"


# Chart payloads (never sent to the LLM - it only sees chart_available = the title):
#   {"type": "line_signals", "title", "time", "series", "units", "freq"}     measured signals over time
#   {"type": "anomaly", "title", "time", "scores", "threshold", ...}          detector score over time
#   {"type": "bar", "title", "categories", "values", "value_label"}          counts or rates by category
def _bar_chart(title: str, counts: dict, value_label: str) -> dict | None:
    if not counts:
        return None
    return {"type": "bar", "title": title, "categories": [str(k) for k in counts],
            "values": [float(v) for v in counts.values()], "value_label": value_label}


# ---------------------------------------------------------------- fleet and substation facts
@tool()
def list_substations(manufacturer: int | None = None, configuration_type: str | None = None) -> tuple:
    """List the substations in the dataset with their configuration, data period and number of fault records.

    Use for fleet questions: "how many substations are there?", "which substations have hot water?",
    "which substation has the most faults?". Optional filters: manufacturer (1 or 2), configuration_type
    (e.g. "SH + DHW"; SH = space heating, DHW = domestic hot water).
    """
    cov = _coverage()[["manufacturer", "substation_id", "start", "end", "days_with_data"]]
    ct = load_reference("configuration_types")[["manufacturer", "substation_id", "configuration_type"]]
    faults = load_reference("faults").groupby(["manufacturer", "substation_id"]).size().rename("fault_records")
    d = (cov.merge(ct, on=["manufacturer", "substation_id"], how="left")
            .merge(faults, on=["manufacturer", "substation_id"], how="left"))
    d["fault_records"] = d.fault_records.fillna(0).astype(int)
    d["configuration_type"] = d.configuration_type.fillna("unknown")
    if manufacturer is not None:
        d = d[d.manufacturer == manufacturer]
    if configuration_type is not None:
        options = sorted(ct.configuration_type.dropna().unique())
        if configuration_type not in options:
            raise ToolInputError(f"unknown configuration_type {configuration_type!r}", f"choose from {options}")
        d = d[d.configuration_type == configuration_type]
    d = d.sort_values(["manufacturer", "substation_id"])
    # compact rows: this list goes to the LLM, so every field costs tokens ("M1-21" = manufacturer 1, substation 21)
    rows = [{"substation": _station_label(r.manufacturer, r.substation_id), "configuration": r.configuration_type,
             "data": f"{str(r.start)[:10]} to {str(r.end)[:10]}", "fault_records": r.fault_records}
            for r in d.itertuples()]
    result = {"count": len(d),
              "by_manufacturer": d.manufacturer.value_counts().sort_index().to_dict(),
              "by_configuration_type": d.configuration_type.value_counts().to_dict(),
              "fault_records_total": int(d.fault_records.sum()),
              "substations": rows}
    source = {"data": ["data/processed/metadata/coverage.parquet",
                       "data/processed/reference/configuration_types.parquet",
                       "data/processed/reference/faults.parquet"],
              "method": "table lookup",
              "note": "93 substations have time-series data; the dataset lists 95 configurations"}
    chart = _bar_chart("Substations by configuration type", result["by_configuration_type"], "substations")
    return result, source, chart


@tool()
def get_substation_info(manufacturer: int, substation_id: int) -> tuple:
    """Facts about one substation: configuration, data period and gaps, typical heat power (90th percentile, kW),
    available signals, fault reports (count and list) and maintenance-log entries by type. Use before
    analysing a substation, or for questions like "what do we know about substation M1-21?", "how big is M2-4?",
    "what is the typical heat power of M1-21?".
    """
    row = _check_station(manufacturer, substation_id)
    ct = load_reference("configuration_types")
    cfg = ct[(ct.manufacturer == manufacturer) & (ct.substation_id == substation_id)].configuration_type
    gaps = pd.read_parquet(PROC / "metadata" / "gaps.parquet")
    gaps = gaps[(gaps.manufacturer == manufacturer) & (gaps.substation_id == substation_id)]
    cm = pd.read_parquet(PROC / "metadata" / "column_map.parquet")
    cols = set(cm[(cm.manufacturer == manufacturer) & (cm.substation_id == substation_id)].column)
    faults = load_reference("faults")
    f = faults[(faults.manufacturer == manufacturer) & (faults.substation_id == substation_id)].sort_values("report_date")
    dist = load_reference("disturbances")
    dist = dist[(dist.manufacturer == manufacturer) & (dist.substation_id == substation_id)]

    result = {
        "substation": _station_label(manufacturer, substation_id),
        "configuration_type": cfg.iloc[0] if len(cfg) else "unknown",
        "data_from": row.start, "data_to": row.end, "days_with_data": row.days_with_data,
        "gaps": {"count": len(gaps), "total_hours": round(float(gaps.hours.sum()), 1),
                 "longest_hours": round(float(gaps.hours.max()), 1) if len(gaps) else 0.0},
        "typical_heat_power_kw_p90": round(float(row.heat_power_kw_p90), 1),
        "available_signals": [k for k, (c, _, _) in SIGNALS.items() if c in cols],
        "fault_record_count": len(f),
        "fault_records": [{"record_id": r.record_id, "report_date": str(r.report_date)[:10],
                           "problem": r.problem_en, "cause": r.fault_label} for r in f.itertuples()],
        # the maintenance log (disturbances table) is a different source: its "fault" entries are log lines, not
        # fault reports - named so the LLM does not count them as faults
        "maintenance_log_entries_by_type": dist.type.value_counts().to_dict(),
        "note": "fault_record_count is the number of fault reports. maintenance_log_entries_by_type counts lines "
                "in the maintenance log and is not a fault count.",
    }
    source = {"data": [_rel(ts_file(manufacturer, substation_id)), "data/processed/metadata/coverage.parquet",
                       "data/processed/metadata/gaps.parquet", "data/processed/reference/faults.parquet",
                       "data/processed/reference/disturbances.parquet"],
              "method": "table lookup", "records": f.record_id.tolist()}
    return result, source, None


# ---------------------------------------------------------------- time series
@tool(cache=True)
def get_signal_summary(manufacturer: int, substation_id: int, start: str, end: str,
                       signals: list[str] | None = None) -> tuple:
    """Measured values of one substation between start and end (at most 366 days): mean, min, max and missing
    share per signal, plus a chart series. Use for "what was the return temperature of M1-21 in January 2018?"
    or to look at what happened around a fault. Signal names: outdoor_temperature, heat_power, flow,
    primary_supply_temperature, primary_return_temperature, heating_supply_temperature, heating_setpoint,
    hot_water_supply_temperature, hot_water_setpoint, hot_water_storage_temperature.
    """
    row = _check_station(manufacturer, substation_id)
    t0, t1 = _parse_time(start, "start"), _parse_time(end, "end")
    if t0 is None or t1 is None or t1 <= t0:
        raise ToolInputError("start and end are required and end must be after start", "e.g. start=2018-01-01, end=2018-01-08")
    if (t1 - t0).days > MAX_SUMMARY_DAYS:
        raise ToolInputError(f"window too long ({(t1 - t0).days} days)", f"use at most {MAX_SUMMARY_DAYS} days")
    if t1 <= row.start or t0 >= row.end:
        raise ToolInputError("window is outside this substation's data",
                             f"data available from {str(row.start)[:10]} to {str(row.end)[:10]}")
    signals = signals or DEFAULT_SIGNALS
    unknown = [s for s in signals if s not in SIGNALS]
    if unknown:
        raise ToolInputError(f"unknown signals {unknown}", f"choose from {list(SIGNALS)}")
    raw = load_station(manufacturer, substation_id, [SIGNALS[s][0] for s in signals], start=t0, end=t1)
    expected_rows = int((t1 - t0) / pd.Timedelta("10min"))
    stats, missing_signals = {}, []
    for s in signals:
        col, unit, desc = SIGNALS[s]
        if col not in raw:
            missing_signals.append(s)
            continue
        v = raw[col]
        stats[s] = {"description": desc, "unit": unit, "mean": round(float(v.mean()), 2) if v.notna().any() else None,
                    "min": round(float(v.min()), 2) if v.notna().any() else None,
                    "max": round(float(v.max()), 2) if v.notna().any() else None,
                    "missing_share": round(1 - v.notna().sum() / max(expected_rows, 1), 3)}
    span_days = (t1 - t0).total_seconds() / 86400
    freq = "1h" if span_days <= 7 else "6h" if span_days <= 45 else "1D"
    chart_df = raw.resample(freq).mean() if len(raw) else raw
    chart = {"type": "line_signals",
             "title": f"{_station_label(manufacturer, substation_id)} measurements {t0:%Y-%m-%d} to {t1:%Y-%m-%d}",
             "freq": freq, "time": [t.isoformat() for t in chart_df.index],
             "series": {s: chart_df[SIGNALS[s][0]].round(2).tolist() for s in stats},
             "units": {s: SIGNALS[s][1] for s in stats}}
    result = {"substation": _station_label(manufacturer, substation_id), "start": t0, "end": t1,
              "rows": len(raw), "signals": stats, "not_measured_at_this_substation": missing_signals}
    source = {"data": [_rel(ts_file(manufacturer, substation_id))], "method": "mean/min/max of 10-minute values",
              "window": [t0, t1]}
    return result, source, chart


# ---------------------------------------------------------------- anomaly detector
@tool(cache=True)
def score_anomaly(manufacturer: int, substation_id: int, end: str | None = None, days: int = 7) -> tuple:
    """Run the anomaly detector on one substation for the `days` (1-14) before `end` (default: end of its data).
    It learns normal behaviour from the year before the window and reports how far the window deviates
    (score in "normal spread" units; alarm if the peak reaches the threshold). Use for "is something wrong with
    M1-21?", "was M2-5 behaving abnormally in early January 2019?". Always report the detector's reliability
    with the result: it is a screening tool, not a diagnosis.
    """
    row = _check_station(manufacturer, substation_id)
    cfg = _detector_config()
    if not 1 <= days <= 14:
        raise ToolInputError(f"days={days} out of range", "use 1 to 14 days (the detector was evaluated on 7)")
    t_end = _parse_time(end, "end") or row.end.ceil("10min")
    t_start = t_end - pd.Timedelta(days=days)
    if t_end <= row.start or t_start >= row.end:
        raise ToolInputError("window is outside this substation's data",
                             f"data available from {str(row.start)[:10]} to {str(row.end)[:10]}")
    case = SimpleNamespace(manufacturer=manufacturer, substation_id=substation_id,
                           train_start=t_start - pd.Timedelta(days=cfg["max_train_days"]), train_end=t_start,
                           test_start=t_start, test_end=t_end)
    train, test, stats = split_case(case)
    clean_days = stats["train_rows_clean"] / 144
    if clean_days < MIN_CLEAN_TRAIN_DAYS:
        raise ToolInputError(f"only {clean_days:.1f} clean training days before the window (need {MIN_CLEAN_TRAIN_DAYS})",
                             "choose a later window: the detector needs history without recorded faults")
    models = M.fit_case(train)
    if not models or test.empty:
        raise ToolInputError("no usable signals or no data in the window", "check get_substation_info for gaps")
    scores = M.score_frame(models, test)
    threshold = cfg["threshold"]
    comb = scores["combined"].dropna()
    if comb.empty:
        raise ToolInputError("the window has too little data to score", "choose another window")
    peak_t = comb.idxmax()
    sig_cols = [c for c in scores if c != "combined"]
    per_signal = {s: {"meaning": DETECTOR_SIGNAL_NAMES[s],
                      "peak_abs_score": round(float(scores[s].abs().max()), 1) if scores[s].notna().any() else None,
                      "direction_at_peak": None if pd.isna(scores[s].get(peak_t)) else
                      ("above normal" if scores[s][peak_t] > 0 else "below normal")}
                  for s in sig_cols}
    top = scores.loc[peak_t, sig_cols].abs().idxmax()
    above = comb[comb >= threshold]

    faults = load_reference("faults")
    near = faults[(faults.manufacturer == manufacturer) & (faults.substation_id == substation_id)
                  & (faults.report_date >= t_start - pd.Timedelta(days=14)) & (faults.report_date <= t_end + pd.Timedelta(days=14))]
    result = {
        "substation": _station_label(manufacturer, substation_id), "window": [t_start, t_end],
        "peak_score": round(float(comb.max()), 1), "peak_time": peak_t, "threshold": threshold,
        "alarm": bool(comb.max() >= threshold),
        "first_alarm_time": above.index[0] if len(above) else None,
        "hours_above_threshold": round(len(above) / 6, 1),
        "strongest_signal": top, "strongest_signal_meaning": DETECTOR_SIGNAL_NAMES[top],
        "signals": per_signal,
        "training_days_used": round(clean_days, 1),
        "known_fault_records_within_14_days": [{"record_id": r.record_id, "report_date": str(r.report_date)[:10],
                                                "problem": r.problem_en} for r in near.itertuples()],
    }
    ev = cfg["evaluation"]
    source = {"data": [_rel(ts_file(manufacturer, substation_id)), "data/processed/model/detector_config.json"],
              "method": "gradient-boosted normal-behaviour models + setpoint rules (notebook 05); residuals smoothed "
                        f"over {cfg['smoothing']}, scored in robust-spread units; trained on the {cfg['max_train_days']} days "
                        "before the window without recorded events",
              "window": [t_start, t_end], "records": near.record_id.tolist(),
              "reliability": {"detection_rate": ev["detection_rate"], "false_alarm_rate": ev["false_alarm_rate"],
                              "auc": ev["auc_combined"],
                              "meaning": f"in testing the detector caught {ev['detection_rate']:.0%} of faults in the week "
                                         f"before the report and raised an alarm in {ev['false_alarm_rate']:.0%} of normal weeks"}}
    hourly = scores.resample("1h").mean()
    top_model = models[top]
    actual = test[top].resample("1h").mean()
    expected = (pd.Series(top_model.estimator.predict(test[top_model.inputs]), index=test.index).resample("1h").mean()
                if top_model.estimator is not None else None)
    chart = {"type": "anomaly",
             "title": f"{_station_label(manufacturer, substation_id)} anomaly score {t_start:%Y-%m-%d} to {t_end:%Y-%m-%d}",
             "freq": "1h", "time": [t.isoformat() for t in hourly.index], "threshold": threshold,
             "scores": {c: hourly[c].round(2).tolist() for c in hourly},
             "top_signal": top, "top_signal_actual": actual.round(2).tolist(),
             "top_signal_expected": expected.round(2).tolist() if expected is not None else None}
    return result, source, chart


@tool()
def get_detector_performance() -> tuple:
    """How reliable the anomaly detector is: detection rate, false-alarm rate, warning time and results by
    problem type, from the evaluation in notebook 05. Use for "how accurate is the detector?" or "can it detect
    leaks?".
    """
    cfg = _detector_config()
    path = MODEL_DIR / "case_scores.parquet"
    s = pd.read_parquet(path)
    faults = s[s.kind == "fault"]
    by_problem = (faults.groupby("problem").alarm.agg(["sum", "count"])
                  .assign(rate=lambda d: (d["sum"] / d["count"]).round(2)))
    result = {
        "threshold": cfg["threshold"], **cfg["evaluation"],
        "median_warning_hours_before_report": round(float(faults.loc[faults.alarm, "lead_time_h"].median()), 1),
        "detected_by_problem": {p: {"detected": int(r["sum"]), "cases": int(r["count"]), "rate": r.rate}
                                for p, r in by_problem.iterrows()},
        "limitations": ["evaluated on 49 fault cases and 65 normal weeks only",
                        "most false alarms come from the heating setpoint rule (switch-off periods)",
                        "warning time is measured to the customer report, not to the true fault start"],
    }
    source = {"data": ["data/processed/model/detector_config.json", "data/processed/model/case_scores.parquet"],
              "method": "evaluation in notebook 05 (fixed threshold, 7-day windows)"}
    chart = _bar_chart("Share of fault cases detected, by reported problem",
                       {p: r.rate for p, r in by_problem.sort_values("rate").iterrows()}, "detection rate")
    return result, source, chart


# ---------------------------------------------------------------- fault records
@tool()
def get_fault_history(manufacturer: int | None = None, substation_id: int | None = None, problem: str | None = None,
                      cause: str | None = None, start: str | None = None, end: str | None = None) -> tuple:
    """Count and list recorded faults with optional filters (manufacturer, substation_id, problem, cause, report
    date range). Use for counting and listing: "how many leakages were reported?", "which faults did M1-21 have?",
    "most common causes of no heat?". For "has something similar happened?" use search_fault_records instead.
    Problems: no heat, not enough heat, no dhw, leakage, noise, other, meter, pressure fluctuations.
    """
    f = load_reference("faults")
    if problem is not None and problem not in set(f.problem_en):
        raise ToolInputError(f"unknown problem {problem!r}", f"choose from {sorted(f.problem_en.unique())}")
    t0, t1 = _parse_time(start, "start"), _parse_time(end, "end")
    if manufacturer is not None:
        f = f[f.manufacturer == manufacturer]
    if substation_id is not None:
        f = f[f.substation_id == substation_id]
    if problem is not None:
        f = f[f.problem_en == problem]
    if cause is not None:
        f = f[f.fault_label.str.contains(cause, case=False, regex=False)]
    if t0 is not None:
        f = f[f.report_date >= t0]
    if t1 is not None:
        f = f[f.report_date < t1]
    f = f.sort_values("report_date")
    limit = 50
    result = {"count": len(f),
              "by_problem": f.problem_en.value_counts().to_dict(),
              "by_cause": f.fault_label.value_counts().to_dict(),
              "records": [{"record_id": r.record_id, "substation": _station_label(r.manufacturer, r.substation_id),
                           "report_date": str(r.report_date)[:10], "problem": r.problem_en, "cause": r.fault_label}
                          for r in f.head(limit).itertuples()],
              "truncated": len(f) > limit}
    source = {"data": ["data/processed/reference/faults.parquet"], "method": "filter and count",
              "records": f.record_id.tolist()}
    # one problem type selected -> show its causes; otherwise show the problem mix
    if problem is not None or f.problem_en.nunique() == 1:
        chart = _bar_chart(f"Recorded causes ({len(f)} faults)", result["by_cause"], "fault records")
    else:
        chart = _bar_chart(f"Reported problems ({len(f)} faults)", result["by_problem"], "fault records")
    return result, source, chart


@tool()
def get_fault_record(record_id: str) -> tuple:
    """The full text and details of one fault record by its record_id (e.g. "m1_e47"): problem, diagnosed cause,
    technician's action, dates, and whether the detector caught it. Use to show the evidence behind a citation.
    """
    f = load_reference("faults")
    r = f[f.record_id == record_id]
    if r.empty:
        raise ToolInputError(f"no fault record {record_id!r}", "record_ids look like m1_e47 or m2_e12")
    r = r.iloc[0]
    result = {"record_id": record_id, "substation": _station_label(r.manufacturer, r.substation_id),
              "report_date": r.report_date, "problem": r.problem_en, "cause": r.fault_label,
              "action": r.event_description_en, "possible_anomaly_start": r.possible_anomaly_start,
              "possible_anomaly_end": r.possible_anomaly_end, "monitoring_potential": r.monitoring_potential}
    path = MODEL_DIR / "case_scores.parquet"
    if path.exists():
        s = pd.read_parquet(path)
        s = s[s.case_id == record_id]
        result["detector"] = ({"evaluated": True, "alarm": bool(s.alarm.iloc[0]), "peak_score": round(float(s.score_max.iloc[0]), 1),
                               "strongest_signal": s.top_signal.iloc[0],
                               "warning_hours_before_report": None if pd.isna(s.lead_time_h.iloc[0])
                               else round(float(s.lead_time_h.iloc[0]), 1)}
                              if len(s) else {"evaluated": False, "reason": "not enough clean training data or not a usable case"})
    source = {"data": ["data/processed/reference/faults.parquet", "data/processed/model/case_scores.parquet"],
              "method": "record lookup", "records": [record_id]}
    return result, source, None


_SEARCH = None


def _search_engine():
    global _SEARCH
    if _SEARCH is None:
        from .retrieval import get_client, load_search
        try:
            client = get_client()
        except RuntimeError:
            client = None                     # no API key -> FaultRecordSearch falls back to keyword search
        _SEARCH = load_search(client=client)
    return _SEARCH


@tool()
def search_fault_records(query: str, k: int = 3, manufacturer: int | None = None, problem: str | None = None,
                         substation_id: int | None = None) -> tuple:
    """Find past fault records similar to a described problem: "has this happened before and what fixed it?".
    Use ONLY for questions about past faults, their causes and fixes. Not for counting faults (use
    get_fault_history) or for fleet questions (use list_substations). Returns status "no_match" when nothing is
    similar enough - then say that no similar past case was found.
    """
    if not query or not query.strip():
        raise ToolInputError("empty query", "describe the problem in words, e.g. 'radiators cold, no heat'")
    if not 1 <= k <= 10:
        raise ToolInputError(f"k={k} out of range", "use 1 to 10")
    engine = _search_engine()
    out = engine.search(query, k=k, manufacturer=manufacturer, problem=problem, substation_id=substation_id)
    result = {key: out[key] for key in ("status", "results") if key in out}
    for rec in result.get("results", []):
        if rec.get("detector_lead_time_h") is not None:
            rec["detector_lead_time_h"] = round(rec["detector_lead_time_h"], 1)
    if "best_score" in out:
        result["best_similarity"] = out["best_score"]
    ev = engine.config.get("evaluation", {})
    source = {"data": ["data/processed/rag/fault_records.parquet", "data/processed/rag/faults.faiss"],
              "method": (f"semantic search (embedding model {engine.config.get('embed_model')}, FAISS)"
                       if out["method"] == "semantic" else "keyword search (TF-IDF)")
                      + (f"; {out['note']}" if "note" in out else ""),
              "similarity_threshold": out["threshold"],
              "records": [r["record_id"] for r in out.get("results", [])],
              "reliability": {"hit_rate_at_3": ev.get("loo_hit_rate_at_3", {}).get(out["method"]),
                              "meaning": "share of past faults whose cause appeared among the top 3 similar records"}}
    return result, source, None

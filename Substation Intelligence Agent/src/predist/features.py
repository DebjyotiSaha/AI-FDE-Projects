"""Feature building and train/test splitting for the normal-behaviour model (designed in notebook 04).

Column prefixes:  X_ = model inputs,  y_ = model targets,  r_ = rule residuals (no model needed).
"""
import numpy as np
import pandas as pd

from .data import load_reference, load_station

RAW_COLUMNS = [
    "outdoor_temperature", "p_net_supply_temperature",
    "s_hc1_supply_temperature_setpoint", "s_dhw_supply_temperature_setpoint",
    "p_net_meter_heat_power", "p_net_return_temperature",
    "s_hc1_supply_temperature", "s_dhw_supply_temperature", "in_first_month",
]
TARGETS = ["y_heat_power", "y_return_temp"]
RULES = ["r_hc1_tracking_error", "r_dhw_tracking_error"]
WARMUP = pd.Timedelta(days=3)          # extra history so 72 h rolling features are complete


def _rolling_mean(s: pd.Series, window: str) -> pd.Series:
    n = int(pd.Timedelta(window) / pd.Timedelta("10min"))
    return s.rolling(window, min_periods=max(1, n // 2)).mean()   # need at least half the window present


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn cleaned station data into X_ inputs, y_ targets and r_ rule residuals. Uses only past data."""
    idx = raw.index
    out = pd.DataFrame(index=idx)
    hour = idx.hour + idx.minute / 60
    out["X_hour_sin"], out["X_hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    doy = idx.dayofyear
    out["X_doy_sin"], out["X_doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    out["X_dayofweek"] = idx.dayofweek
    out["X_weekend"] = (idx.dayofweek >= 5).astype(int)
    if "outdoor_temperature" in raw:
        t = raw.outdoor_temperature
        out["X_outdoor"] = t
        for w in ["6h", "24h", "72h"]:
            out[f"X_outdoor_{w}"] = _rolling_mean(t, w)
    for col, name in [("p_net_supply_temperature", "X_primary_supply"),
                      ("s_hc1_supply_temperature_setpoint", "X_hc1_setpoint"),
                      ("s_dhw_supply_temperature_setpoint", "X_dhw_setpoint")]:
        if col in raw:
            out[name] = raw[col]
    for col, name in [("p_net_meter_heat_power", "y_heat_power"), ("p_net_return_temperature", "y_return_temp")]:
        if col in raw:
            out[name] = raw[col]
    for circ, name in [("s_hc1", "r_hc1_tracking_error"), ("s_dhw", "r_dhw_tracking_error")]:
        a, s = f"{circ}_supply_temperature", f"{circ}_supply_temperature_setpoint"
        if a in raw and s in raw:
            out[name] = raw[a] - raw[s]
    if "in_first_month" in raw:
        out["in_first_month"] = raw.in_first_month
    return out


def disturbance_mask(index, mfr, sid, before_days=7, after_days=2) -> np.ndarray:
    """True for timestamps near any recorded disturbance (fault, task or activity) at this substation."""
    dist = load_reference("disturbances")
    mask = np.zeros(len(index), dtype=bool)
    events = dist[(dist.manufacturer == mfr) & (dist.substation_id == sid)].event_start
    for t in events:
        mask |= (index >= t - pd.Timedelta(days=before_days)) & (index < t + pd.Timedelta(days=after_days))
    return mask


def split_case(case) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(clean training features, test features, stats) for one evaluation case (a row of cases.parquet)."""
    raw = load_station(case.manufacturer, case.substation_id, RAW_COLUMNS,
                       start=case.train_start - WARMUP, end=case.test_end)
    feats = build_features(raw)
    in_train = (feats.index >= case.train_start) & (feats.index < case.train_end)
    in_test = (feats.index >= case.test_start) & (feats.index < case.test_end)
    near_dist = disturbance_mask(feats.index, case.manufacturer, case.substation_id)
    first_month = (feats["in_first_month"].to_numpy(dtype=bool) if "in_first_month" in feats
                   else np.zeros(len(feats), bool))
    has_target = feats.filter(like="y_").notna().any(axis=1).to_numpy()

    keep = in_train & ~near_dist & ~first_month & has_target
    stats = {
        "train_rows_window": int(in_train.sum()),
        "removed_disturbance": int((in_train & near_dist).sum()),
        "removed_first_month": int((in_train & first_month & ~near_dist).sum()),
        "removed_no_target": int((in_train & ~near_dist & ~first_month & ~has_target).sum()),
        "train_rows_clean": int(keep.sum()),
        "test_rows": int(in_test.sum()),
        "n_inputs": feats.filter(like="X_").shape[1],
        "has_heat_power": "y_heat_power" in feats, "has_return_temp": "y_return_temp" in feats,
        "has_hc1_rule": "r_hc1_tracking_error" in feats, "has_dhw_rule": "r_dhw_tracking_error" in feats,
    }
    return feats[keep], feats[in_test], stats

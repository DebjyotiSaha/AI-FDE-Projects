"""Normal-behaviour models and anomaly scores (designed in notebook 05).

For each evaluation case:
  * one gradient-boosted model per target (heat power, primary return temperature) learns "normal" from the
    clean training window;
  * residual = actual - expected; rule residuals (tracking errors) need no model;
  * every residual is smoothed over 6 h and divided by its own normal spread -> a score in "spread units";
  * the combined score at each moment is the largest absolute score over all signals.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import RULES, TARGETS

MAX_TRAIN_DAYS = 365        # learn from the most recent year: older behaviour may no longer apply
VALIDATION_SHARE = 0.2      # last 20% of the (time-ordered) training data -> honest residual spread
SMOOTH = "6h"               # residuals are averaged over 6 h before scoring
MIN_SPREAD = {"y_heat_power": 0.5, "y_return_temp": 0.3, "r_hc1_tracking_error": 0.3, "r_dhw_tracking_error": 0.3}


def smooth(s: pd.Series) -> pd.Series:
    n = int(pd.Timedelta(SMOOTH) / pd.Timedelta("10min"))
    return s.rolling(SMOOTH, min_periods=n // 2).mean()


def robust_spread(s: pd.Series) -> float:
    """1.4826 x median absolute deviation: like a standard deviation, but not inflated by a few outliers."""
    s = s.dropna()
    return float(1.4826 * (s - s.median()).abs().median()) if len(s) else np.nan


@dataclass
class SignalModel:
    name: str
    center: float
    spread: float
    estimator: object = None            # None for rule signals
    inputs: list = field(default_factory=list)
    val_mae: float = np.nan

    def residual(self, feats: pd.DataFrame) -> pd.Series:
        if self.estimator is None:
            return feats[self.name]
        expected = pd.Series(self.estimator.predict(feats[self.inputs]), index=feats.index)
        return feats[self.name] - expected

    def score(self, feats: pd.DataFrame) -> pd.Series:
        return (smooth(self.residual(feats)) - self.center) / self.spread


def fit_signal(train: pd.DataFrame, name: str) -> SignalModel | None:
    d = train.dropna(subset=[name])
    d = d[d.index >= d.index.max() - pd.Timedelta(days=MAX_TRAIN_DAYS)] if len(d) else d
    if len(d) < 144 * 7:                                  # less than a week of target data
        return None
    cut = d.index[int(len(d) * (1 - VALIDATION_SHARE))]
    fit_part, val_part = d[d.index < cut], d[d.index >= cut]
    if name in RULES:
        res = smooth(val_part[name])
        return SignalModel(name, center=float(res.median()), spread=max(robust_spread(res), MIN_SPREAD[name]))
    inputs = [c for c in d.columns if c.startswith("X_")]
    est = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, min_samples_leaf=50,
                                        early_stopping=False, random_state=0)
    est.fit(fit_part[inputs], fit_part[name])
    sm = SignalModel(name, center=0.0, spread=1.0, estimator=est, inputs=inputs)
    raw_res = sm.residual(val_part)
    res = smooth(raw_res)
    sm.center, sm.spread = float(res.median()), max(robust_spread(res), MIN_SPREAD[name])
    sm.val_mae = float(raw_res.abs().mean())
    return sm


def fit_case(train: pd.DataFrame) -> dict[str, SignalModel]:
    models = {}
    for name in TARGETS + RULES:
        if name in train:
            m = fit_signal(train, name)
            if m is not None:
                models[name] = m
    return models


def run_case(case):
    """Train on one case's clean training window and score its test window -> (models, test features, scores)."""
    from .features import split_case
    train, test, _ = split_case(case)
    models = fit_case(train)
    return models, test, score_frame(models, test)


def score_frame(models: dict, feats: pd.DataFrame) -> pd.DataFrame:
    """Per-signal scores plus the combined score (largest absolute score) for every timestamp."""
    scores = pd.DataFrame({name: m.score(feats) for name, m in models.items()}, index=feats.index)
    scores["combined"] = scores.abs().max(axis=1, skipna=True)
    scores.loc[scores.drop(columns="combined").isna().all(axis=1), "combined"] = np.nan
    return scores

"""Paths and loaders for the cleaned data written by notebooks 01, 02 and 04."""
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]          # src/predist/data.py -> project root
PROC = ROOT / "data" / "processed"
TS = PROC / "timeseries"
MODEL_DIR = PROC / "model"

REFERENCE_TABLES = ["faults", "disturbances", "normal_events", "configuration_types", "feature_descriptions"]


def ts_file(mfr: int, sid: int) -> Path:
    return TS / f"m{mfr}_s{sid}.parquet"


def load_station(mfr, sid, columns=None, start=None, end=None) -> pd.DataFrame:
    """One substation's cleaned 10-minute data, indexed by timestamp.

    Only the requested columns and time range are read. Requested columns the substation
    does not have are silently skipped - check df.columns when it matters.
    """
    path = ts_file(mfr, sid)
    available = pq.read_schema(path).names
    cols = None if columns is None else ["timestamp"] + [c for c in columns if c in available]
    filters = []
    if start is not None:
        filters.append(("timestamp", ">=", pd.Timestamp(start)))
    if end is not None:
        filters.append(("timestamp", "<", pd.Timestamp(end)))
    df = pd.read_parquet(path, columns=cols, filters=filters or None)
    return df.set_index("timestamp").sort_index()


@lru_cache(maxsize=None)
def _reference(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROC / "reference" / f"{name}.parquet")


def load_reference(name: str) -> pd.DataFrame:
    """A cleaned reference table (a copy, so callers can modify it safely)."""
    if name not in REFERENCE_TABLES:
        raise ValueError(f"unknown table {name!r}; choose from {REFERENCE_TABLES}")
    return _reference(name).copy()


def load_cases() -> pd.DataFrame:
    """The evaluation cases written by notebook 04 (SAVE = True)."""
    path = MODEL_DIR / "cases.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run notebook 04 with SAVE = True")
    return pd.read_parquet(path)

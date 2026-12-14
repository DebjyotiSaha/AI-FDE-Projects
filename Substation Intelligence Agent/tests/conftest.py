"""Shared set-up for the tests.

The tests never call OpenAI: the key loader is replaced so that any attempt raises, the fault search falls back to
keyword search, and the agent tests use a scripted fake LLM. Running them costs nothing and needs no .env.

Run from the project folder:  python -m pytest
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from predist import retrieval as R  # noqa: E402


def _api_disabled(*args, **kwargs):
    raise RuntimeError("OpenAI API disabled in tests")


R.get_client = _api_disabled          # no key is read and no money is spent, whatever is in .env

TIMESERIES = ROOT / "data" / "processed" / "timeseries"
needs_timeseries = pytest.mark.skipif(
    not any(TIMESERIES.glob("*.parquet")),
    reason="time series not extracted - unzip data/zips/*.zip into data/processed/timeseries (see README)")


@pytest.fixture(scope="session")
def toolbox():
    from predist.toolbox import LocalToolbox
    return LocalToolbox()


@pytest.fixture
def fake_embed():
    """Deterministic unit vectors from word counts - stands in for the embedding model."""
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(n_features=512, alternate_sign=False, norm="l2")
    return lambda texts: hv.transform(list(texts)).toarray().astype(np.float32)


@pytest.fixture
def same_vector_embed():
    """Every text gets the SAME vector (similarity 1.0), so only the entity check can keep questions apart."""
    return lambda texts: np.ones((len(list(texts)), 8), dtype=np.float32) / np.sqrt(8)

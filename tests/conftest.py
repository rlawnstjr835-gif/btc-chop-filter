import numpy as np
import pandas as pd
import pytest


def make_ohlc(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """Synthetic OHLC random walk with regime changes (trend / range)."""
    rng = np.random.default_rng(seed)
    drift = np.where((np.arange(n) // 150) % 2 == 0, 0.0008, 0.0)
    ret = drift + rng.normal(0, 0.01, n)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.006, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    idx = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


@pytest.fixture(scope="session")
def ohlc() -> pd.DataFrame:
    return make_ohlc()

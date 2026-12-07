"""Sanity tests for the example backtest engine (examples/engine.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import engine  # noqa: E402


def _df(opens, closes):
    n = len(opens)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC"),
        "open": opens, "high": np.maximum(opens, closes) + 1, "low": np.minimum(opens, closes) - 1,
        "close": closes,
    })


def test_fill_at_next_open_and_fees():
    #            bar: 0    1    2    3    4
    opens = [100, 100, 110, 120, 120.0]
    closes = [100, 105, 115, 120, 130.0]
    df = _df(opens, closes)
    target = pd.Series([0, 1, 1, 1, 1.0])  # long signal on bar 1's close -> fill at bar 2's open (110)
    eq, trades, _ = engine.run(df, target, None, start=1, end=4)
    assert len(trades) == 1 and trades[0].entry_px == 110.0 and trades[0].exit_px == 130.0  # forced close at last close
    fee = engine.FEE
    assert trades[0].pnl_pct == pytest.approx((130 / 110) * (1 - fee) ** 2 - 1)
    assert eq.iloc[-1] == pytest.approx(1 + trades[0].pnl_pct)


def test_short_pnl():
    df = _df([100, 100, 100, 90, 90.0], [100, 100, 100, 90, 90.0])
    target = pd.Series([0, -1, -1, -1, -1.0])
    _, trades, _ = engine.run(df, target, None, 1, 4)
    fee = engine.FEE
    assert trades[0].side == "short"
    assert trades[0].pnl_pct == pytest.approx(0.10 - fee - fee * 0.9)


def test_choppy_entry_is_skipped_and_never_retried():
    df = _df([100.0] * 6, [100.0] * 6)
    target = pd.Series([0, 1, 1, 1, 1, 1.0])
    chop = pd.Series([False, True, False, False, False, False])  # the entry bar (1) is choppy
    _, trades, share = engine.run(df, target, chop, 1, 5)
    assert trades == []
    assert share == pytest.approx(1 / 4)


def test_split_samples():
    s = engine.split_samples(1000)
    assert s["full"] == (150, 999)
    assert s["in-sample"][0] == 150 and s["out-of-sample"][1] == 999
    assert s["in-sample"][1] + 1 == s["out-of-sample"][0]
    with pytest.raises(ValueError):
        engine.split_samples(200)

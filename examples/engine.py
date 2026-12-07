"""Minimal long/short backtest engine used by the examples.

Rules (no lookahead):
  * A target position is decided on a *closed* bar ``t`` and filled at the open of bar ``t+1``.
  * Taker fee on notional for every entry and every exit.
  * 100% of equity per trade, linear USDT-margined PnL for shorts.
  * Each sample starts flat and force-closes on its last bar's close (exit fee included).
  * No slippage and no perpetual funding payments.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from chopfilter import gate_position

FEE = 0.0005  # 0.05% taker per side


@dataclass
class Trade:
    side: str
    entry_time: str
    entry_px: float
    exit_time: str
    exit_px: float
    pnl_pct: float
    bars_held: int


def round_trip_pnl(side: str, entry: float, exit_px: float, fee: float = FEE) -> float:
    if side == "long":
        return (exit_px / entry) * (1 - fee) * (1 - fee) - 1.0
    if side == "short":
        return (entry - exit_px) / entry - fee - fee * (exit_px / entry)
    raise ValueError(side)


def ema_state(close: pd.Series, fast: int = 20, slow: int = 50) -> pd.Series:
    """Desired position from an EMA cross: +1 while fast > slow, -1 while fast < slow."""
    f = close.ewm(span=fast, adjust=False).mean()
    s = close.ewm(span=slow, adjust=False).mean()
    return np.sign(f - s)


def run(df: pd.DataFrame, raw_target: pd.Series, choppy: pd.Series | None,
        start: int, end: int, fee: float = FEE) -> tuple[pd.Series, list[Trade], float]:
    """Backtest bars ``[start, end]`` (integer positions, inclusive).

    ``raw_target`` is the strategy's own desired position; ``choppy`` (or ``None`` for the
    baseline) is a chop flag from ``chopfilter``. Returns (equity per bar close, trades,
    share of signal bars flagged choppy).
    """
    assert 0 < start < end < len(df)
    if choppy is None:
        choppy = pd.Series(False, index=df.index)
    sl = slice(start, end + 1)
    pos_series = gate_position(
        raw_target.iloc[sl], choppy.iloc[sl], prev_target=float(raw_target.iloc[start - 1])
    ).to_numpy()
    opens, closes = df["open"].to_numpy(), df["close"].to_numpy()
    times = df["timestamp"].to_numpy()

    eq, pos, entry_px, entry_i = 1.0, 0, np.nan, -1
    equity = np.empty(end - start + 1)
    trades: list[Trade] = []

    def close_trade(i: int, px: float) -> None:
        nonlocal eq, pos
        side = "long" if pos == 1 else "short"
        pnl = round_trip_pnl(side, entry_px, px, fee)
        eq *= 1.0 + pnl
        trades.append(Trade(side, str(pd.Timestamp(times[entry_i])), float(entry_px),
                            str(pd.Timestamp(times[i])), float(px), float(pnl), int(i - entry_i)))
        pos = 0

    for k, i in enumerate(range(start, end + 1)):
        if k > 0 and pos_series[k - 1] != pos:  # decided on bar i-1's close, fill at bar i's open
            if pos != 0:
                close_trade(i, opens[i])
            want = int(pos_series[k - 1])
            if want != 0:
                pos, entry_px, entry_i = want, float(opens[i]), i
        if pos == 0:
            equity[k] = eq
        else:
            equity[k] = eq * (1.0 + round_trip_pnl("long" if pos == 1 else "short", entry_px, closes[i], fee))
        if i == end and pos != 0:
            close_trade(i, closes[i])
            equity[k] = eq

    chop_share = float(choppy.iloc[start:end].mean()) if end > start else 0.0
    return pd.Series(equity, index=df.index[start : end + 1], name="equity"), trades, chop_share


def metrics(label: str, sample: str, eq: pd.Series, trades: list[Trade], chop_share: float,
            ts: pd.Series) -> dict:
    days = (pd.Timestamp(ts.loc[eq.index[-1]]) - pd.Timestamp(ts.loc[eq.index[0]])).total_seconds() / 86400
    pnls = [t.pnl_pct for t in trades]
    gp = sum(p for p in pnls if p > 0)
    gl = abs(sum(p for p in pnls if p <= 0))
    return {
        "label": label,
        "sample": sample,
        "start": str(pd.Timestamp(ts.loc[eq.index[0]])),
        "end": str(pd.Timestamp(ts.loc[eq.index[-1]])),
        "bars": int(len(eq)),
        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1.0),
        "max_drawdown": float((eq / eq.cummax() - 1.0).min()),
        "trades": len(trades),
        "win_rate": (sum(p > 0 for p in pnls) / len(pnls)) if pnls else 0.0,
        "profit_factor": (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0),
        "trades_per_day": len(trades) / days if days > 0 else 0.0,
        "chop_share": chop_share,
    }


def buy_and_hold(df: pd.DataFrame, start: int, end: int, fee: float = FEE) -> dict:
    """Long at bar ``start``'s open, exit at bar ``end``'s close; drawdown on the close path."""
    entry = float(df["open"].iloc[start])
    path = df["close"].iloc[start : end + 1] / entry
    return {
        "total_return": float(df["close"].iloc[end] / entry * (1 - fee) * (1 - fee) - 1.0),
        "max_drawdown": float((path / path.cummax() - 1.0).min()),
    }


def split_samples(n_bars: int, warmup: int = 150, oos_frac: float = 0.30) -> dict[str, tuple[int, int]]:
    """Full / in-sample / out-of-sample bar ranges: the last ``oos_frac`` of post-warmup bars is OOS."""
    first, last = warmup, n_bars - 1
    split = first + int(round((last - first + 1) * (1.0 - oos_frac)))
    if split <= first + 50 or split >= last - 50:
        raise ValueError("not enough bars for an in-sample/out-of-sample split")
    return {"full": (first, last), "in-sample": (first, split - 1), "out-of-sample": (split, last)}


__all__ = ["FEE", "Trade", "ema_state", "run", "metrics", "buy_and_hold", "split_samples", "asdict"]

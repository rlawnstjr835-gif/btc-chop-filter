"""Chop / trend-strength indicators on OHLC data.

Every function is a pure function of a pandas DataFrame (columns ``high``,
``low``, ``close``) or a close Series and returns a Series with the same index.

No lookahead: the value at bar ``t`` is computed only from bars ``<= t``.
Appending future bars never changes earlier values. Bars where the indicator is
not yet meaningful (warmup) are ``NaN``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "true_range",
    "wilder_smooth",
    "adx",
    "choppiness_index",
    "bb_width",
    "bb_width_percentile",
]

_OHLC_ERR = "DataFrame is missing required column(s): {}"


def _require(df: pd.DataFrame, cols: tuple[str, ...]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(_OHLC_ERR.format(", ".join(missing)))


def _check_n(n: int, name: str = "n") -> None:
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError(f"{name} must be an integer >= 2, got {n!r}")


def true_range(df: pd.DataFrame) -> pd.Series:
    """Wilder's true range: ``max(H-L, |H-prevC|, |L-prevC|)``.

    The first bar has no previous close, so it falls back to ``H-L``.
    """
    _require(df, ("high", "low", "close"))
    prev_c = df["close"].shift(1)
    parts = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()],
        axis=1,
    )
    return parts.max(axis=1)


def wilder_smooth(s: pd.Series, n: int) -> pd.Series:
    """Wilder / RMA smoothing (EMA with ``alpha = 1/n``), seeded with the first value."""
    _check_n(n)
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average Directional Index (Wilder), range 0-100.

    Low values (classically ``< 20``) mean a weak trend, i.e. a ranging market.
    The first ``2*n - 1`` bars are returned as ``NaN`` because the recursive
    smoothing has not settled yet.
    """
    _require(df, ("high", "low", "close"))
    _check_n(n)
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr = wilder_smooth(true_range(df), n)
    plus_di = 100.0 * wilder_smooth(plus_dm, n) / atr
    minus_di = 100.0 * wilder_smooth(minus_dm, n) / atr
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    out = wilder_smooth(dx, n)
    out.iloc[: 2 * n - 1] = np.nan
    out.name = f"adx_{n}"
    return out


def choppiness_index(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Choppiness Index, range 0-100.

    ``100 * log10(sum(TR, n) / (maxHigh_n - minLow_n)) / log10(n)``.
    High values (classically ``> 61.8``) mean a choppy, sideways market; low
    values (``< 38.2``) mean a trending one. First ``n - 1`` bars are ``NaN``.
    """
    _require(df, ("high", "low", "close"))
    _check_n(n)
    sum_tr = true_range(df).rolling(n, min_periods=n).sum()
    hh = df["high"].rolling(n, min_periods=n).max()
    ll = df["low"].rolling(n, min_periods=n).min()
    rng = (hh - ll).replace(0, np.nan)
    out = 100.0 * np.log10(sum_tr / rng) / np.log10(n)
    out.name = f"ci_{n}"
    return out


def bb_width(close: pd.Series | pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    """Bollinger bandwidth: ``(upper - lower) / middle`` = ``2*k*std / SMA``.

    Uses the population standard deviation (``ddof=0``), like most charting
    packages. Accepts a close Series or a DataFrame with a ``close`` column.
    First ``n - 1`` bars are ``NaN``.
    """
    _check_n(n)
    if isinstance(close, pd.DataFrame):
        _require(close, ("close",))
        close = close["close"]
    mid = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    out = 2.0 * k * std / mid
    out.name = f"bbw_{n}"
    return out


def bb_width_percentile(
    close: pd.Series | pd.DataFrame, n: int = 20, k: float = 2.0, lookback: int = 100
) -> pd.Series:
    """Percentile rank (0-100) of Bollinger bandwidth within the trailing ``lookback`` bars.

    The window includes the current bar, so the rank at ``t`` uses only data up
    to ``t``. A low rank means a volatility squeeze. Warmup is
    ``n + lookback - 2`` bars of ``NaN``.
    """
    _check_n(lookback, "lookback")
    width = bb_width(close, n=n, k=k)
    values = width.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) >= lookback:
        windows = sliding_window_view(values, lookback)
        full = ~np.isnan(windows).any(axis=1)
        last = windows[:, -1][:, None]
        with np.errstate(invalid="ignore"):
            rank = 100.0 * (windows <= last).mean(axis=1)
        out[lookback - 1 :] = np.where(full, rank, np.nan)
    return pd.Series(out, index=width.index, name=f"bbw_pctl_{n}_{lookback}")

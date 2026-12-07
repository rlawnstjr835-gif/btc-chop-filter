#!/usr/bin/env python3
"""
Honest BTC 4H trend + chop-filter backtest.

Rules (no lookahead):
  - Indicators use closed bars only.
  - A signal on bar t is filled at bar t+1 open.
  - Taker fee 0.05% of notional on each entry and each exit.
  - Baseline is always-in: EMA(20)/EMA(50) close cross, long and short.
  - Filtered variants only skip new entries while chop is flagged;
    opposite-cross always exits to flat (no flip into chop).
  - Open trade at the end of a sample is marked out at the last close, with exit fee.

Parameters are textbook defaults. A few ADX thresholds are reported in full
so a single lucky cutoff is not cherry-picked.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "btc_usdt_swap_4h.csv"
FEE = 0.0005  # 0.05% taker per side
WARMUP = 150  # bars dropped before the first allowed signal (covers BB percentile 100 + EMA 50)
OOS_FRAC = 0.30

# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def wilder_smooth(s: pd.Series, n: int) -> pd.Series:
    """Wilder / RMA smoothing used by ADX and ATR."""
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_c = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_c).abs(),
            (df["low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = true_range(df)
    atr = wilder_smooth(tr, n)
    plus_di = 100.0 * wilder_smooth(pd.Series(plus_dm, index=df.index), n) / atr
    minus_di = 100.0 * wilder_smooth(pd.Series(minus_dm, index=df.index), n) / atr
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / denom
    return wilder_smooth(dx, n)


def choppiness_index(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tr = true_range(df)
    sum_tr = tr.rolling(n, min_periods=n).sum()
    hh = df["high"].rolling(n, min_periods=n).max()
    ll = df["low"].rolling(n, min_periods=n).min()
    rng = (hh - ll).replace(0, np.nan)
    return 100.0 * np.log10(sum_tr / rng) / np.log10(n)


def bb_width_percentile(close: pd.Series, n: int = 20, k: float = 2.0, lookback: int = 100) -> pd.Series:
    """Percentile rank of Bollinger bandwidth over `lookback` bars (population stdev)."""
    mid = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    width = (4.0 * k / 2.0) * std / mid  # (upper-lower)/mid = 4*std/mid when k=2
    # percentile rank of the current value within the trailing window, excluding lookahead
    # rolling apply is slow-ish but n=7k is fine
    def _rank(x: np.ndarray) -> float:
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return 100.0 * (valid <= valid[-1]).mean()

    return width.rolling(lookback, min_periods=lookback).apply(_rank, raw=True)


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    side: str
    entry_time: str
    entry_px: float
    exit_time: str
    exit_px: float
    pnl_pct: float
    bars_held: int


@dataclass
class Metrics:
    label: str
    sample: str
    start: str
    end: str
    bars: int
    calendar_days: float
    total_return: float
    max_drawdown: float
    trades: int
    win_rate: float
    profit_factor: float
    trades_per_day: float
    chop_share: float
    avg_hold_bars: float
    final_equity: float


def _round_trip_pnl(side: str, entry: float, exit_px: float) -> float:
    if side == "long":
        gross = exit_px / entry - 1.0
        # fees on entry notional and exit notional
        return (1.0 + gross) * (1.0 - FEE) * (1.0 - FEE) - 1.0
    if side == "short":
        # linear USDT-margined perp: pnl = (entry-exit)/entry minus both fees
        return (entry - exit_px) / entry - FEE - FEE * (exit_px / entry)
    raise ValueError(side)


def run_backtest(
    df: pd.DataFrame,
    chop: pd.Series | None,
    start_idx: int,
    end_idx: int,
) -> tuple[pd.Series, list[Trade], float]:
    """
    Run between inclusive integer positions [start_idx, end_idx] of df.
    Signals on bar i use only data through i, fill at open of i+1.
    `chop` is aligned to df.index; True means skip new entries.
    Starts flat. Force-closes on the last bar close.
    Returns equity marked at each bar close (index = df.index[start_idx:end_idx+1]),
    the trade list, and the fraction of signal-bars flagged as chop (within range,
    after we are allowed to trade — i.e. from start_idx to end_idx-1, since the
    last bar cannot generate a fill).
    """
    n = len(df)
    assert 0 <= start_idx < end_idx < n

    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    times = df["timestamp"].to_numpy()
    # intended position after processing a close (for fill on next open)
    # signal computed on close: +1 long, -1 short, 0 stay flat (filtered)
    ema_fast = df["ema20"].to_numpy()
    ema_slow = df["ema50"].to_numpy()
    if chop is None:
        chop_arr = np.zeros(n, dtype=bool)
    else:
        chop_arr = chop.fillna(False).to_numpy()

    equity = np.ones(end_idx - start_idx + 1, dtype=float)
    trades: list[Trade] = []

    pos = 0  # current position at/after opens
    entry_px = np.nan
    entry_i = -1
    pending = 0  # target position to take at next open
    eq = 1.0
    chop_flags = 0
    chop_total = 0

    def close_trade(i: int, px: float) -> None:
        nonlocal eq, pos, entry_px, entry_i
        if pos == 0:
            return
        side = "long" if pos == 1 else "short"
        pnl = _round_trip_pnl(side, entry_px, px)
        eq *= 1.0 + pnl
        trades.append(
            Trade(
                side=side,
                entry_time=str(pd.Timestamp(times[entry_i])),
                entry_px=float(entry_px),
                exit_time=str(pd.Timestamp(times[i])),
                exit_px=float(px),
                pnl_pct=float(pnl),
                bars_held=int(i - entry_i),
            )
        )
        pos = 0
        entry_px = np.nan
        entry_i = -1

    def open_trade(i: int, px: float, side_pos: int) -> None:
        nonlocal pos, entry_px, entry_i
        pos = side_pos
        entry_px = float(px)
        entry_i = i

    # Walk bars in [start_idx, end_idx]
    # At bar i open: fill pending from previous close (if i > start_idx)
    # At bar i close: mark equity; if i < end_idx set pending from signal; if i == end_idx force close
    for offset, i in enumerate(range(start_idx, end_idx + 1)):
        # fill at open
        if offset > 0 and pending != pos:
            if pos != 0:
                close_trade(i, opens[i])
            if pending != 0:
                open_trade(i, opens[i], pending)
        pending = pos  # default: hold

        # mark at close
        if pos == 1:
            mtm = eq * (closes[i] / entry_px) * (1.0 - FEE)  # entry fee already "owed"; show approx MTM before exit fee
            # more honest MTM: apply entry fee already in eq? We apply both fees only at close_trade.
            # During the hold, equity should reflect unrealized gross after entry fee only.
            # Simpler consistent mark: equity_curve uses close-to-close MTM with entry fee already
            # deducted at fill, exit fee only at exit. Adjust:
            # After fill, eq is still pre-trade (we multiply eq only on close_trade).
            # So mark: eq * (1 + gross_unrealized - entry_fee) roughly.
            # Clean approach: deduct entry fee at fill into eq, mark unrealized, deduct exit fee at exit.
            # I'll recompute mark from stored eq (pre-trade) and current price:
            mtm = eq * (1.0 + _round_trip_pnl("long", entry_px, closes[i]))
        elif pos == -1:
            mtm = eq * (1.0 + _round_trip_pnl("short", entry_px, closes[i]))
        else:
            mtm = eq
        equity[offset] = mtm

        if i == end_idx:
            # force close at last close
            if pos != 0:
                close_trade(i, closes[i])
                equity[offset] = eq
            break

        # signal on this close, for next open
        # need previous ema values; skip if not ready
        if i == 0 or np.isnan(ema_fast[i]) or np.isnan(ema_slow[i]) or np.isnan(ema_fast[i - 1]) or np.isnan(ema_slow[i - 1]):
            pending = 0
            continue

        long_cross = ema_fast[i] > ema_slow[i] and ema_fast[i - 1] <= ema_slow[i - 1]
        short_cross = ema_fast[i] < ema_slow[i] and ema_fast[i - 1] >= ema_slow[i - 1]

        is_chop = bool(chop_arr[i])
        chop_total += 1
        if is_chop:
            chop_flags += 1

        desired = pos
        if long_cross:
            desired = 1
        elif short_cross:
            desired = -1

        if desired != pos:
            if desired == 0:
                pending = 0
            elif is_chop:
                # skip new entry; if we were in the opposite side, exit to flat
                pending = 0
            else:
                pending = desired
        else:
            pending = pos

    eq_series = pd.Series(equity, index=df.index[start_idx : end_idx + 1], name="equity")
    chop_share = (chop_flags / chop_total) if chop_total else 0.0
    return eq_series, trades, chop_share


def max_drawdown(eq: pd.Series) -> float:
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return float(dd.min())


def summarize(
    label: str,
    sample: str,
    eq: pd.Series,
    trades: list[Trade],
    chop_share: float,
    ts: pd.Series,
) -> Metrics:
    if len(eq) == 0:
        raise ValueError("empty equity")
    start = pd.Timestamp(ts.loc[eq.index[0]])
    end = pd.Timestamp(ts.loc[eq.index[-1]])
    days = (end - start).total_seconds() / 86400.0
    pnls = [t.pnl_pct for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    if gl == 0:
        pf = float("inf") if gp > 0 else 0.0
    else:
        pf = gp / gl
    wr = (len(wins) / len(pnls)) if pnls else 0.0
    hold = float(np.mean([t.bars_held for t in trades])) if trades else 0.0
    return Metrics(
        label=label,
        sample=sample,
        start=str(start),
        end=str(end),
        bars=int(len(eq)),
        calendar_days=float(days),
        total_return=float(eq.iloc[-1] / eq.iloc[0] - 1.0),
        max_drawdown=max_drawdown(eq),
        trades=len(trades),
        win_rate=float(wr),
        profit_factor=float(pf),
        trades_per_day=float(len(trades) / days) if days > 0 else 0.0,
        chop_share=float(chop_share),
        avg_hold_bars=hold,
        final_equity=float(eq.iloc[-1]),
    )


def metrics_to_row(m: Metrics) -> dict:
    d = asdict(m)
    return d


def main() -> None:
    raw = pd.read_csv(CSV)
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw["ts"], unit="ms", utc=True),
            "open": raw["open"].astype(float),
            "high": raw["high"].astype(float),
            "low": raw["low"].astype(float),
            "close": raw["close"].astype(float),
        }
    )
    df.index = pd.RangeIndex(len(df))

    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)
    df["adx14"] = adx(df, 14)
    df["ci14"] = choppiness_index(df, 14)
    df["bbwp"] = bb_width_percentile(df["close"], 20, 2.0, 100)

    # Filter definitions (True = chop, skip entries). NaN treated as not-chop later,
    # but we only start after WARMUP so they should be defined.
    filters = {
        "baseline": None,
        "ADX(14) < 20": df["adx14"] < 20,
        "ADX(14) < 25": df["adx14"] < 25,
        "CI(14) > 61.8": df["ci14"] > 61.8,
        "BB width pctl < 20": df["bbwp"] < 20,
    }

    first = WARMUP
    last = len(df) - 1
    # split by bar count of the tradable window
    tradable = last - first + 1
    split = first + int(round(tradable * (1.0 - OOS_FRAC)))
    # split is the first OOS bar; IS is [first, split-1], OOS is [split, last]
    # For a clean close, IS ends at split-1, OOS starts at split (flat).
    if split <= first + 50 or split >= last - 50:
        raise SystemExit("bad split")

    samples = {
        "full": (first, last),
        "in-sample": (first, split - 1),
        "out-of-sample": (split, last),
    }

    equity_full: dict[str, pd.Series] = {}
    all_metrics: list[Metrics] = []
    all_trades: dict[str, dict[str, list[Trade]]] = {}

    for label, chop in filters.items():
        all_trades[label] = {}
        for sample, (a, b) in samples.items():
            eq, trades, chop_share = run_backtest(df, chop, a, b)
            m = summarize(label, sample, eq, trades, chop_share, df["timestamp"])
            all_metrics.append(m)
            all_trades[label][sample] = trades
            if sample == "full":
                # reindex to timestamps for plotting
                eq = eq.copy()
                eq.index = df.loc[eq.index, "timestamp"]
                equity_full[label] = eq

    # Save indicators + flags for the price chart
    flags = df[["timestamp", "open", "high", "low", "close", "ema20", "ema50", "adx14", "ci14", "bbwp"]].copy()
    for label, chop in filters.items():
        if chop is None:
            flags[label] = False
        else:
            flags[label] = chop.fillna(False)
    flags.to_csv(ROOT / "indicators.csv", index=False)

    # Trades
    rows = []
    for label, by_sample in all_trades.items():
        for sample, trades in by_sample.items():
            for t in trades:
                rows.append({"label": label, "sample": sample, **asdict(t)})
    pd.DataFrame(rows).to_csv(ROOT / "trades.csv", index=False)

    metrics_df = pd.DataFrame([metrics_to_row(m) for m in all_metrics])
    metrics_df.to_csv(ROOT / "metrics.csv", index=False)

    split_ts = str(df.loc[split, "timestamp"])
    is_start = str(df.loc[first, "timestamp"])
    is_end = str(df.loc[split - 1, "timestamp"])
    oos_start = str(df.loc[split, "timestamp"])
    oos_end = str(df.loc[last, "timestamp"])
    data_start = str(df.loc[0, "timestamp"])
    data_end = str(df.loc[last, "timestamp"])  # last bar used in backtest is last confirmed

    meta = {
        "source": "OKX public API /api/v5/market/history-candles + /api/v5/market/candles",
        "instrument": "BTC-USDT-SWAP",
        "timeframe": "4H",
        "data_start_utc": data_start,
        "data_end_utc": data_end,
        "bars_total": int(len(df)),
        "warmup_bars": WARMUP,
        "fee_per_side": FEE,
        "strategy": "EMA 20/50 close cross, long and short, fill next open",
        "split": {
            "rule": "last 30% of post-warmup bars are out-of-sample; IS and OOS are run separately starting flat",
            "in_sample": [is_start, is_end],
            "out_of_sample": [oos_start, oos_end],
            "split_bar_utc": split_ts,
            "first_tradable_utc": is_start,
        },
    }
    with open(ROOT / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Pretty print
    def fmt_ret(x: float) -> str:
        return f"{x*100:+.2f}%"

    def fmt_dd(x: float) -> str:
        return f"{x*100:.2f}%"

    def fmt_pf(x: float) -> str:
        if not np.isfinite(x):
            return "inf"
        return f"{x:.3f}"

    print("DATA", data_start, "->", data_end, "bars", len(df))
    print("IS ", is_start, "->", is_end)
    print("OOS", oos_start, "->", oos_end)
    print()
    cols = ["label", "sample", "total_return", "max_drawdown", "trades", "win_rate",
            "profit_factor", "trades_per_day", "chop_share", "avg_hold_bars"]
    show = metrics_df[cols].copy()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.float_format", lambda x: f"{x: .6f}")
    print(show.to_string(index=False))

    # Also print a compact percent table
    print("\n=== compact ===")
    for sample in ["full", "in-sample", "out-of-sample"]:
        print(f"\n{sample}")
        sub = metrics_df[metrics_df["sample"] == sample]
        for _, r in sub.iterrows():
            print(
                f"  {r['label']:<22} ret={r['total_return']*100:+7.2f}%  "
                f"dd={r['max_drawdown']*100:7.2f}%  n={int(r['trades']):4d}  "
                f"wr={r['win_rate']*100:5.1f}%  pf={r['profit_factor']:5.3f}  "
                f"t/d={r['trades_per_day']:.3f}  chop={r['chop_share']*100:5.1f}%"
            )

    # Save equity curves
    eq_df = pd.DataFrame({k: v for k, v in equity_full.items()})
    eq_df.to_csv(ROOT / "equity_full.csv")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dark-theme proof charts for the BTC chop-filter backtest."""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parent
FEE = 0.0005

BG = "#0b0f14"
AXBG = "#0b0f14"
FG = "#e6edf3"
MUTED = "#8b949e"
DIM = "#3d444d"
BLUE = "#6ea8fe"
GREEN = "#3dd68c"
GRAY = "#8b949e"
ORANGE = "#f0a050"
RED = "#f85149"
SHADE = "#3dd68c"

plt.rcParams.update(
    {
        "font.family": "IBM Plex Sans",
        "font.size": 12,
        "text.color": FG,
        "axes.labelcolor": FG,
        "axes.edgecolor": DIM,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": BG,
        "axes.facecolor": AXBG,
        "savefig.facecolor": BG,
        "savefig.edgecolor": BG,
        "axes.grid": True,
        "grid.color": "#21262d",
        "grid.linewidth": 0.8,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "figure.dpi": 140,
    }
)


def contiguous_spans(mask: pd.Series, times: pd.Series):
    """Yield (start_ts, end_ts) for runs of True in mask. times aligned to mask index."""
    m = mask.fillna(False).to_numpy()
    t = pd.to_datetime(times).to_numpy()
    i = 0
    n = len(m)
    while i < n:
        if not m[i]:
            i += 1
            continue
        j = i
        while j < n and m[j]:
            j += 1
        # extend the end by one bar so the shade covers the last flagged candle
        start = t[i]
        end = t[min(j, n - 1)]
        if j < n:
            end = t[j]
        yield start, end
        i = j


def buy_and_hold(ind: pd.DataFrame, start: pd.Timestamp) -> pd.Series:
    sub = ind[ind["timestamp"] >= start].copy()
    entry = float(sub.iloc[0]["open"])
    eq = (sub["close"] / entry) * (1.0 - FEE)  # entry fee in; exit fee only at the end visually small
    # show a clean close/open path starting near 1
    eq = sub["close"] / entry
    eq.index = sub["timestamp"]
    eq.name = "buy_and_hold"
    # normalize so first close mark starts consistently; first point use 1.0 at first timestamp
    # Keep close/entry so first mark may be slightly != 1 if close != open
    return eq


def format_pct(x: float, signed: bool = True) -> str:
    if signed:
        return f"{x*100:+.2f}%"
    return f"{x*100:.2f}%"


def plot_equity() -> Path:
    eq = pd.read_csv(ROOT / "equity_full.csv", index_col=0, parse_dates=True)
    eq.index = pd.to_datetime(eq.index, utc=True)
    metrics = pd.read_csv(ROOT / "metrics.csv")
    ind = pd.read_csv(ROOT / "indicators.csv", parse_dates=["timestamp"])
    ind["timestamp"] = pd.to_datetime(ind["timestamp"], utc=True)

    split = pd.Timestamp("2025-12-19 12:00:00+00:00")
    start = eq.index[0]
    bh = buy_and_hold(ind, start)

    fig = plt.figure(figsize=(16, 9), dpi=140)
    gs = GridSpec(2, 1, height_ratios=[3.05, 1.12], hspace=0.22, left=0.07, right=0.975, top=0.86, bottom=0.09)
    ax = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])
    ax_tbl.axis("off")

    ax.plot(bh.index, bh.values, color=GRAY, lw=1.3, ls="--", label="Buy and hold", zorder=2, alpha=0.9)
    ax.plot(eq.index, eq["baseline"], color=BLUE, lw=2.15, label="Baseline  EMA 20/50", zorder=3)
    ax.plot(eq.index, eq["ADX(14) < 20"], color=GREEN, lw=2.35, label="Filtered  skip entry if ADX(14) < 20", zorder=4)

    ax.axvline(split, color=ORANGE, lw=1.15, ls="--", alpha=0.95, zorder=5)
    ymin, ymax = ax.get_ylim()
    # annotate split after ylim is known — set later

    ax.set_yscale("linear")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _=None: f"{y:.1f}×"))
    ax.set_ylabel("Equity (start = 1.0×)")
    ax.set_xlim(eq.index[0], eq.index[-1])
    loc = mdates.MonthLocator(bymonth=[1, 5, 9])
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", labelbottom=True, labelsize=11)
    ax.tick_params(axis="y", labelsize=11)

    # fill under filtered? skip, too busy
    ax.legend(loc="upper left", fontsize=12, ncol=1, labelcolor=FG, frameon=False)
    ax.set_title("")  # figure title used instead

    # IS / OOS labels near the split line
    ytop = max(eq["ADX(14) < 20"].max(), eq["baseline"].max(), bh.max()) * 1.04
    ax.set_ylim(0.55, ytop)
    ax.text(
        split - pd.Timedelta(days=18),
        ytop * 0.99,
        "in-sample  →",
        ha="right",
        va="top",
        color=MUTED,
        fontsize=10.5,
    )
    ax.text(
        split + pd.Timedelta(days=18),
        ytop * 0.99,
        "←  out-of-sample (last 30%)",
        ha="left",
        va="top",
        color=ORANGE,
        fontsize=10.5,
    )

    fig.suptitle(
        "Does a sideways-market filter help a BTC trend system?",
        fontsize=22,
        fontweight="bold",
        color=FG,
        x=0.07,
        ha="left",
        y=0.975,
    )
    fig.text(
        0.07,
        0.918,
        "EMA 20/50 close cross, long and short  ·  signal on close, fill next open  ·  0.05% taker fee per side",
        fontsize=13.0,
        color="#c9d1d9",
        ha="left",
    )

    # Metrics table: full + OOS for baseline, ADX<20, and buy-and-hold note
    def row(label, sample):
        r = metrics[(metrics["label"] == label) & (metrics["sample"] == sample)].iloc[0]
        return r

    # BH metrics for full / OOS
    last = ind.iloc[-1]
    first = ind[ind["timestamp"] >= start].iloc[0]
    is_end = ind[ind["timestamp"] <= pd.Timestamp("2025-12-19 08:00:00+00:00")].iloc[-1]
    oos_first = ind[ind["timestamp"] >= split].iloc[0]
    bh_full = (last["close"] / first["open"]) * (1 - FEE) * (1 - FEE) - 1
    bh_oos = (last["close"] / oos_first["open"]) * (1 - FEE) * (1 - FEE) - 1
    # BH max DD on close path
    bh_path = ind.loc[ind["timestamp"] >= start, ["timestamp", "close"]].copy()
    bh_eq = bh_path["close"] / first["open"]
    bh_dd = float((bh_eq / bh_eq.cummax() - 1).min())
    oos_path = ind.loc[ind["timestamp"] >= split, "close"]
    bh_oos_eq = oos_path / oos_first["open"]
    bh_oos_dd = float((bh_oos_eq / bh_oos_eq.cummax() - 1).min())

    b_f, a_f = row("baseline", "full"), row("ADX(14) < 20", "full")
    b_o, a_o = row("baseline", "out-of-sample"), row("ADX(14) < 20", "out-of-sample")

    col_labels = [
        "",
        "Full return",
        "Full max DD",
        "Full trades",
        "Full win rate",
        "Full PF",
        "OOS return",
        "OOS max DD",
        "OOS trades",
    ]
    cell = [
        [
            "Buy and hold",
            format_pct(bh_full),
            format_pct(bh_dd, signed=True),
            "1",
            "—",
            "—",
            format_pct(bh_oos),
            format_pct(bh_oos_dd, signed=True),
            "1",
        ],
        [
            "Baseline  EMA 20/50",
            format_pct(b_f["total_return"]),
            format_pct(b_f["max_drawdown"], signed=True),
            f"{int(b_f['trades'])}",
            f"{b_f['win_rate']*100:.1f}%",
            f"{b_f['profit_factor']:.2f}",
            format_pct(b_o["total_return"]),
            format_pct(b_o["max_drawdown"], signed=True),
            f"{int(b_o['trades'])}",
        ],
        [
            "Filter  ADX(14) < 20",
            format_pct(a_f["total_return"]),
            format_pct(a_f["max_drawdown"], signed=True),
            f"{int(a_f['trades'])}",
            f"{a_f['win_rate']*100:.1f}%",
            f"{a_f['profit_factor']:.2f}",
            format_pct(a_o["total_return"]),
            format_pct(a_o["max_drawdown"], signed=True),
            f"{int(a_o['trades'])}",
        ],
    ]

    table = ax_tbl.table(
        cellText=cell,
        colLabels=col_labels,
        loc="upper center",
        cellLoc="center",
        colLoc="center",
        bbox=[0.0, 0.18, 1.0, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (r, c), cell_obj in table.get_celld().items():
        cell_obj.set_edgecolor("#2a3038")
        cell_obj.set_linewidth(0.6)
        cell_obj.set_height(0.22)
        if r == 0:
            cell_obj.set_facecolor("#151b23")
            cell_obj.set_text_props(color=MUTED, fontfamily="IBM Plex Sans", fontsize=9.5, fontweight="bold")
        else:
            label = cell[r - 1][0]
            if "Filter" in label:
                cell_obj.set_facecolor("#10231a")
            elif "Baseline" in label:
                cell_obj.set_facecolor("#101820")
            else:
                cell_obj.set_facecolor("#12161c")
            props = {"fontfamily": "IBM Plex Sans" if c == 0 else "IBM Plex Mono", "color": FG, "fontsize": 11 if c else 10.5}
            if c == 0 and "Filter" in label:
                props["color"] = GREEN
            elif c == 0 and "Baseline" in label:
                props["color"] = BLUE
            elif c == 0:
                props["color"] = MUTED
            # highlight filtered return cells
            if r == 3 and c in (1, 6):
                props["color"] = GREEN
                props["fontweight"] = "medium"
            cell_obj.set_text_props(**props)
        if c == 0:
            cell_obj.set_text_props(ha="left")
            # left pad via text
            cell_obj._loc = "left"  # noqa: SLF001

    fig.text(
        0.07,
        0.028,
        "Source: OKX public API  ·  BTC-USDT-SWAP  4H  ·  2023-08-25 to 2026-12-06 UTC  "
        "(first trade window from 2023-09-19 after a 150-bar warmup)  ·  Fees: 0.05% taker per side.  "
        "ADX < 20 is the pre-set textbook cutoff, not a fit to this sample.",
        fontsize=9.4,
        color=MUTED,
        ha="left",
        va="bottom",
        wrap=False,
    )

    out = ROOT / "equity_curve.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out, "size", out.stat().st_size)
    return out


def plot_price() -> Path:
    ind = pd.read_csv(ROOT / "indicators.csv", parse_dates=["timestamp"])
    ind["timestamp"] = pd.to_datetime(ind["timestamp"], utc=True)
    start = pd.Timestamp("2023-09-19 04:00:00+00:00")
    split = pd.Timestamp("2025-12-19 12:00:00+00:00")
    d = ind[ind["timestamp"] >= start].copy()
    chop = d["ADX(14) < 20"]

    fig = plt.figure(figsize=(16, 9), dpi=140)
    ax = fig.add_axes([0.07, 0.10, 0.905, 0.78])

    # shade first so price sits on top
    first = True
    for a, b in contiguous_spans(chop, d["timestamp"]):
        ax.axvspan(a, b, color=SHADE, alpha=0.13, lw=0, zorder=0, label="ADX(14) < 20  (entries skipped)" if first else None)
        first = False

    ax.plot(d["timestamp"], d["close"], color=FG, lw=1.15, label="BTC-USDT-SWAP  close", zorder=3)
    ax.plot(d["timestamp"], d["ema50"], color=BLUE, lw=1.15, alpha=0.85, label="EMA 50", zorder=2)
    ax.plot(d["timestamp"], d["ema20"], color=ORANGE, lw=1.05, alpha=0.8, label="EMA 20", zorder=2)

    ax.axvline(split, color=ORANGE, lw=1.15, ls="--", alpha=0.9, zorder=4)
    ax.set_xlim(d["timestamp"].iloc[0], d["timestamp"].iloc[-1])
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _=None: f"${y:,.0f}"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 5, 9]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylabel("Price (USDT)")
    ax.legend(loc="upper left", fontsize=12, ncol=1)
    ax.tick_params(labelsize=11)

    ytop = d["close"].max() * 1.06
    ax.set_ylim(d["close"].min() * 0.92, ytop)
    ax.text(split + pd.Timedelta(days=18), ytop * 0.98, "←  out-of-sample", color=ORANGE, fontsize=10.5, va="top")

    fig.suptitle(
        "BTC price with ADX(14) < 20 periods shaded",
        fontsize=22,
        fontweight="bold",
        color=FG,
        x=0.07,
        ha="left",
        y=0.975,
    )
    fig.text(
        0.07,
        0.925,
        "Green bands are bars classified as chop / weak trend. The filtered system stays flat instead of entering there.",
        fontsize=13.0,
        color="#c9d1d9",
        ha="left",
    )
    fig.text(
        0.07,
        0.028,
        "Source: OKX public API  ·  BTC-USDT-SWAP  4H  ·  2023-08-25 to 2026-12-06 UTC  "
        "·  Shading starts after the 150-bar warmup (2023-09-19).  Fees are not shown on this price chart.",
        fontsize=9.4,
        color=MUTED,
        ha="left",
        va="bottom",
    )

    out = ROOT / "price_chop_shading.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out, "size", out.stat().st_size)
    return out


if __name__ == "__main__":
    plot_equity()
    plot_price()

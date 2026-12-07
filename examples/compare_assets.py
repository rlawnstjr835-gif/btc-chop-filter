#!/usr/bin/env python3
"""EMA 20/50 trend system, baseline vs chop-filtered, on OKX perpetuals.

    python examples/compare_assets.py                       # BTC, ETH, XAU
    python examples/compare_assets.py --inst BTC-USDT-SWAP  # one instrument
    python examples/compare_assets.py --end 2026-12-06T20:00:00Z  # pin the data end (default here)

Candles are fetched from OKX's public API at runtime (cached under .cache/, not committed).
Writes results/<inst>_metrics.csv, results/summary.json and charts under docs/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402
from okx_data import describe, fetch_candles  # noqa: E402

from chopfilter import ChopFilter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INSTS = ["BTC-USDT-SWAP", "ETH-USDT-SWAP", "XAU-USDT-SWAP"]
FILTERS: dict[str, ChopFilter | None] = {
    "baseline": None,
    "ADX(14) < 20": ChopFilter("adx", 20),
    "ADX(14) < 25": ChopFilter("adx", 25),
    "CI(14) > 61.8": ChopFilter("ci", 61.8),
    "BB width pctl < 20": ChopFilter("bbw", 20),
}
WARMUP, OOS_FRAC = 150, 0.30


def run_instrument(inst: str, start: str, end: str | None) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    df = fetch_candles(inst, "4H", start=start, end=end)
    info = describe(df)
    raw = engine.ema_state(df["close"], 20, 50)
    samples = engine.split_samples(len(df), WARMUP, OOS_FRAC)
    flags = {name: (f(df) if f else None) for name, f in FILTERS.items()}
    rows, equity = [], {}
    for name, chop in flags.items():
        for sample, (a, b) in samples.items():
            eq, trades, share = engine.run(df, raw, chop, a, b)
            rows.append(engine.metrics(name, sample, eq, trades, share, df["timestamp"]))
            if sample == "full":
                equity[name] = eq.set_axis(df.loc[eq.index, "timestamp"])
    bh = {s: engine.buy_and_hold(df, a, b) for s, (a, b) in samples.items()}
    info.update(
        warmup_bars=WARMUP,
        in_sample=[str(df.timestamp[samples["in-sample"][0]]), str(df.timestamp[samples["in-sample"][1]])],
        out_of_sample=[str(df.timestamp[samples["out-of-sample"][0]]), str(df.timestamp[samples["out-of-sample"][1]])],
        buy_and_hold=bh,
    )
    return df, pd.DataFrame(rows), info, equity


def plot_assets(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3.6 * n), squeeze=False)
    for ax, (inst, r) in zip(axes[:, 0], results.items()):
        eq = r["equity"]
        ax.plot(eq["baseline"].index, eq["baseline"].values, color="#4c78a8", lw=1.5, label="Baseline EMA 20/50")
        ax.plot(eq["ADX(14) < 20"].index, eq["ADX(14) < 20"].values, color="#2ca02c", lw=1.8,
                label="Skip entries when ADX(14) < 20")
        ax.axvline(pd.Timestamp(r["info"]["out_of_sample"][0]), color="#ff7f0e", ls="--", lw=1)
        m = r["metrics"]
        def get(label, sample):
            return m[(m.label == label) & (m["sample"] == sample)].iloc[0]
        txt = "full: base {:+.0%} / ADX<20 {:+.0%}   OOS: base {:+.0%} / ADX<20 {:+.0%}".format(
            get("baseline", "full").total_return, get("ADX(14) < 20", "full").total_return,
            get("baseline", "out-of-sample").total_return, get("ADX(14) < 20", "out-of-sample").total_return)
        ax.set_title(f"{inst} 4H   {txt}", fontsize=10, loc="left")
        ax.set_ylabel("equity (x)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.text(0.99, 0.003, "dashed = out-of-sample start; fees 0.05%/side, no funding/slippage",
             ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inst", nargs="+", default=DEFAULT_INSTS)
    ap.add_argument("--start", default="2023-08-25T04:00:00Z")
    ap.add_argument("--end", default="2026-12-06T20:00:00Z", help="last bar to include (UTC); '' = latest")
    ap.add_argument("--plot", action="store_true", help="write docs/equity_by_asset.png (needs matplotlib)")
    args = ap.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)
    results, summary = {}, {}
    for inst in args.inst:
        df, m, info, equity = run_instrument(inst, args.start, args.end or None)
        m.to_csv(ROOT / "results" / f"{inst}_metrics.csv", index=False)
        results[inst] = {"metrics": m, "info": info, "equity": equity}
        summary[inst] = info
        print(f"\n=== {inst}: {info['bars']} bars {info['start_utc']} -> {info['end_utc']} "
              f"(missing 4H slots: {info['missing_slots']}) ===")
        for sample in ("full", "in-sample", "out-of-sample"):
            bh = info["buy_and_hold"][sample]
            print(f"  {sample:<14} {'buy & hold':<20} ret={bh['total_return']*100:+8.2f}%  dd={bh['max_drawdown']*100:7.2f}%")
            for _, r in m[m["sample"] == sample].iterrows():
                print(f"  {'':<14} {r.label:<20} ret={r.total_return*100:+8.2f}%  dd={r.max_drawdown*100:7.2f}%  "
                      f"n={int(r.trades):4d}  wr={r.win_rate*100:5.1f}%  pf={r.profit_factor:5.2f}  chop={r.chop_share*100:5.1f}%")
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    if args.plot:
        plot_assets(results, ROOT / "docs" / "equity_by_asset.png")


if __name__ == "__main__":
    main()

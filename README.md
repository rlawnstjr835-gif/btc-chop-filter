# btc-chop-filter

Does a standard ADX chop filter help a simple BTC trend strategy? This repo is an honest 4H backtest on OKX `BTC-USDT-SWAP`, built with Grok Bot.

Write-up: [X post](https://x.com/Enjo_Kim/status/2129797256614469818).

![Equity curves: buy and hold vs EMA 20/50 baseline vs ADX(14) < 20 filter](equity_curve.png)

Over 3.3 years, skipping entries when ADX(14) is under 20 raised the EMA 20/50 long/short system's full-sample return from **+156.26%** to **+284.44%** and cut max drawdown from **45.01%** to **37.24%**. The same cutoff also won on a held-out last year. A tighter ADX < 25 cutoff looked better in-sample and then lagged. This is one study on one market, not a live system and not financial advice.

## How to run

```bash
python3 -m pip install -r requirements.txt
python3 fetch_data.py    # downloads OKX public 4H candles (optional if the bundled CSV is present)
python3 backtest.py
python3 plot_charts.py
```

`fetch_data.py` writes `btc_usdt_swap_4h.csv`. A snapshot used for the numbers below (7,199 confirmed 4H bars, about 0.6 MB) is included so you can reproduce the tables without hitting the API. Re-running the fetch will pull a later end date.

Requires Python 3 with pandas, numpy, and matplotlib.

## Data

| | |
|---|---|
| Source | OKX public API, no auth: `/api/v5/market/history-candles` plus `/api/v5/market/candles` for the latest bars |
| Instrument | `BTC-USDT-SWAP` |
| Timeframe | 4-hour candles, confirmed bars only (`confirm=1`) |
| Range | 2023-08-25 04:00 UTC to 2026-12-06 20:00 UTC |
| Bars | 7,199, with no missing 4H slots and no OHLC violations |

## Method

**Baseline.** EMA 20 / EMA 50 close cross, long and short, always in the market after the first signal. Classic defaults, no tuning.

**Execution.** Indicators and signals use closed bars only. A signal on bar *t* is filled at the open of bar *t+1*. No lookahead.

**Costs.** 0.05% taker fee on notional, charged on every entry and every exit. This is a conservative OKX-style taker rate. Funding payments on the perpetual, and slippage, are **not** included.

**Filters.** Same baseline, except new entries are skipped when the market is flagged as choppy. An opposite-side cross during chop exits to flat; it does not flip. Filters and cutoffs are textbook values, not fit to this sample:

1. `ADX(14) < 20` — classic “weak trend” cutoff
2. `ADX(14) < 25` — the other common cutoff, reported so 20 is not cherry-picked
3. Choppiness Index `(14) > 61.8` — the usual “choppy” threshold
4. Bollinger bandwidth (20, 2σ) percentile rank over 100 bars `< 20`

**Warmup.** The first 150 bars are used only to seed EMA, ADX, CI, and the 100-bar bandwidth percentile. Trading starts on 2023-09-19 04:00 UTC.

**In-sample / out-of-sample.** The last 30% of post-warmup bars are held out. In-sample and out-of-sample are run **separately**, each starting flat and force-closing on the last close of that sample (exit fee included).

| Sample | Start (UTC) | End (UTC) |
|---|---|---|
| In-sample (~70%) | 2023-09-19 04:00 | 2025-12-19 08:00 |
| Out-of-sample (~30%) | 2025-12-19 12:00 | 2026-12-06 20:00 |
| Full (continuous) | 2023-09-19 04:00 | 2026-12-06 20:00 |

Because the full run is continuous, `(1 + IS) × (1 + OOS) − 1` is close to, but not identical to, the full-sample return (a trade may span the split in the continuous path).

**Position sizing.** 100% of equity on each trade, linear USDT-margined PnL for shorts.

## Results

Returns are equity-to-equity, including the 0.05% fees. Max drawdown is marked on the bar-close equity curve. Win rate and profit factor use completed trades (open trades are closed at the sample’s last close). Trades/day uses calendar days in the sample. Chop share is the fraction of signal bars the filter flagged.

### Full sample (2023-09-19 to 2026-12-06)

| Variant | Return | Max DD | Trades | Win rate | Profit factor | Trades/day | Chop share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Buy and hold | +72.85% | −66.29% | 1 | — | — | — | — |
| Baseline EMA 20/50 | +156.26% | −45.01% | 125 | 32.8% | 1.593 | 0.106 | 0.0% |
| ADX(14) < 20 | +284.44% | −37.24% | 74 | 37.8% | 2.225 | 0.063 | 26.0% |
| ADX(14) < 25 | +134.53% | −29.11% | 36 | 33.3% | 2.963 | 0.031 | 47.4% |
| CI(14) > 61.8 | +166.46% | −45.01% | 124 | 33.1% | 1.619 | 0.106 | 6.4% |
| BB width pctl < 20 | +272.33% | −40.14% | 102 | 36.3% | 1.924 | 0.087 | 21.6% |

Buy and hold: long at the first tradable open (26,820.3), exit at the last close (46,405.2), 0.05% fee each side. Its max drawdown uses the close path (peak close 125,343 on 2025-10-06, trough 42,251.2 on 2026-12-05).

### In-sample (2023-09-19 to 2025-12-19)

| Variant | Return | Max DD | Trades | Win rate | Profit factor | Trades/day | Chop share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Buy and hold | +228.36% | — | 1 | — | — | — | — |
| Baseline EMA 20/50 | +45.93% | −45.01% | 89 | 30.3% | 1.388 | 0.108 | 0.0% |
| ADX(14) < 20 | +72.86% | −37.24% | 55 | 34.5% | 1.703 | 0.067 | 25.5% |
| ADX(14) < 25 | +93.77% | −29.11% | 28 | 32.1% | 2.823 | 0.034 | 46.9% |
| CI(14) > 61.8 | +45.93% | −45.01% | 89 | 30.3% | 1.388 | 0.108 | 6.3% |
| BB width pctl < 20 | +85.17% | −40.14% | 74 | 33.8% | 1.620 | 0.090 | 21.2% |

### Out-of-sample (2025-12-19 to 2026-12-06)

| Variant | Return | Max DD | Trades | Win rate | Profit factor | Trades/day | Chop share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Buy and hold | −47.41% | −56.54% | 1 | — | — | — | — |
| Baseline EMA 20/50 | +79.02% | −14.06% | 36 | 38.9% | 2.345 | 0.102 | 0.0% |
| ADX(14) < 20 | +122.40% | −12.51% | 19 | 47.4% | 4.734 | 0.054 | 27.2% |
| ADX(14) < 25 | +21.04% | −10.44% | 8 | 37.5% | 3.853 | 0.023 | 48.4% |
| CI(14) > 61.8 | +86.14% | −13.94% | 35 | 40.0% | 2.526 | 0.099 | 6.5% |
| BB width pctl < 20 | +104.98% | −14.06% | 28 | 42.9% | 3.162 | 0.079 | 22.2% |

ADX(14) < 20 is the justified headline filter because it improved return and drawdown in **both** windows. The equity chart above compares that filter with the unfiltered baseline and with buy and hold.

![BTC price with ADX(14) < 20 periods shaded](price_chop_shading.png)

## Takeaway

A standard ADX(14) < 20 entry filter helped this system, in-sample and out-of-sample. Versus the unfiltered EMA cross it raised return and reduced max drawdown in both windows, while cutting trade count by about 40%.

Two other results matter as much as that headline, because they stop the story from being tidier than the data.

1. **The tighter ADX < 25 cutoff is a warning, not a winner.** It looked best in-sample (highest return, lowest drawdown). Out-of-sample it still had a slightly milder drawdown, but return collapsed to +21% against +79% for the baseline and +122% for ADX < 20. It flagged almost half the bars as chop and missed too much of the 2026 trend. This is why ADX < 20, not the in-sample favourite, is treated as the justified filter.

2. **Path dependence is large.** In-sample, Bitcoin was in a bull market: buy and hold returned +228%, and the long/short baseline only +46% because it also took shorts. Out-of-sample, Bitcoin fell from an 88,157 open on 2025-12-19 to a 46,405 close (and a 42,251 trough); buy and hold lost 47%, while the trend system made money on shorts. The filter’s full-sample edge is real in this window, but it is not a claim that the same numbers will repeat, or that this beats buy and hold in every regime.

The other two filters, briefly:

- **CI(14) > 61.8** barely fired on BTC 4H (about 6% of bars). Results are almost the same as the baseline. On this market and timeframe, the textbook 61.8 threshold is too strict to be a useful chop gate.
- **Bollinger width percentile < 20** also improved full-sample and out-of-sample return, with a smaller drawdown improvement than ADX < 20, and with no out-of-sample drawdown improvement versus baseline. Bandwidth squeeze is also not a pure “chop” flag; it can precede breakouts. It is a supportive check, not the primary result.

## Caveats

- One instrument, one timeframe, one trend rule. This is not a robust walk-forward across markets.
- Thresholds were not grid-searched, but two common ADX cutoffs were tested, and they disagree out-of-sample. The ADX < 25 result is a clear overfitting risk: it won in-sample and lagged badly out-of-sample. Any further fitting would overstate the edge.
- Max drawdown is still large: 37% even with the better filter.
- Trade rate is about 0.06–0.11 trades per day (one trade every 9–16 days). This is a 4H swing system, not a 1–2 trades/day desk.
- Win rate in the 30–40% range is normal for trend following (losses are more frequent, winners are larger), which is why profit factor is the more informative quality metric here.
- Costs omitted: slippage and perpetual **funding** fees. Funding especially can change always-in perp results over multi-year holds.
- Past backtests are not a forecast. This repository is research code, **not financial advice**, and not a signal service.

## License

MIT. Copyright (c) 2026 Enjo.

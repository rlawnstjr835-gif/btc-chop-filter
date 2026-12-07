# chopfilter

Small, no-lookahead **chop filters** for trading strategies: ADX, Choppiness Index and Bollinger-width squeeze, as pure pandas functions plus a helper that gates any strategy's entries. Built with Grok Bot.

It started as an honest BTC backtest ([X post](https://x.com/Enjo_Kim/status/2129797256614469818)) asking whether a standard ADX filter helps a simple EMA trend system. This repo is the reusable module behind it, plus the same test on ETH and gold. **Short answer: it helped on BTC and did not generalise to ETH or XAU.** Numbers and caveats below.

![Equity: EMA 20/50 baseline vs ADX(14) < 20 entry filter on BTC, ETH, XAU](docs/equity_by_asset.png)

## Install

```bash
pip install git+https://github.com/rlawnstjr835-gif/btc-chop-filter.git
# or from a clone:  pip install -e .            (examples: pip install -e ".[examples]", tests: pip install -e ".[dev]")
```

Needs Python 3.9+, pandas and numpy.

## Usage

```python
import pandas as pd
from chopfilter import is_choppy, ChopFilter, gate_position

df = pd.read_csv("ohlc.csv", parse_dates=["timestamp"], index_col="timestamp")   # open, high, low, close

choppy = is_choppy(df, method="adx", threshold=20)        # bool Series: True = skip new entries
raw = (df.close.ewm(span=20, adjust=False).mean() > df.close.ewm(span=50, adjust=False).mean()).map({True: 1, False: -1})
position = gate_position(raw, choppy)                      # your strategy's target position, minus entries in chop
# position at bar t is decided on bar t's close: fill it at bar t+1's open

flt = ChopFilter("bbw", 20)                                # reusable object: flt(df) -> bool Series
signals = flt.gate_entries(entry_signal, df)               # or zero out discrete +1/-1 entry events
```

## API

| Function | What it does |
|---|---|
| `is_choppy(df, method="adx", threshold=None, *, nan_is_choppy=False, **params)` | Boolean Series, `True` where bar *t* is choppy (data up to *t* only). Methods: `"adx"` (`ADX(14) < 20`), `"ci"` (`CI(14) > 61.8`), `"bbw"` (BB-width percentile(20, 2σ, 100 bars) `< 20`). Warmup bars are `False` unless `nan_is_choppy=True`. `**params` override indicator settings (`n=`, `k=`, `lookback=`). |
| `ChopFilter(method, threshold, nan_is_choppy, params)` | Frozen config. `f(df)` -> choppy flags, `f.indicator(df)`, `f.gate_entries(signal, df)`, `f.gate_position(target, df)`. |
| `gate_entries(signal, choppy)` | Sets discrete entry signals (`+1`/`-1`) to `0` on choppy bars. |
| `gate_position(target, choppy, *, prev_target=None, initial_position=0)` | Filters a desired-position series. A *new* side is only taken on a non-choppy bar. An opposite signal in chop exits to flat (it does not flip). A skipped entry is not retried later in the same trend leg. |
| `adx(df, n=14)`, `choppiness_index(df, n=14)`, `bb_width(close, n=20, k=2)`, `bb_width_percentile(close, n=20, k=2, lookback=100)`, `true_range(df)`, `wilder_smooth(s, n)` | The raw indicators. Warmup is `NaN`. Everything is type-hinted and documented. |

**No lookahead.** Every value at bar *t* depends only on bars `<= t`. Tests append future bars (and wreck them) and assert earlier values do not change.

## Methods

* **ADX(14) < 20.** Wilder's trend-strength index; below ~20 means little directional movement.
* **Choppiness Index(14) > 61.8.** `100·log10(ΣTR / (maxHigh − minLow)) / log10(n)`; high = sideways. In practice it rarely fires on 4H crypto (5–9% of bars), so it barely changes results.
* **Bollinger bandwidth percentile < 20.** `(upper − lower)/middle` ranked against the last 100 bars. This flags a volatility squeeze, which is not strictly chop (squeezes often precede breakouts).

## Results

Example system: EMA 20/50 close cross, always long or short once started, 4H bars, OKX perpetuals (`BTC/ETH/XAU-USDT-SWAP`), data to 2026-12-06 20:00 UTC. Signals on a closed bar fill at the next bar's open. **Fee 0.05% per side. Funding payments and slippage are NOT included**, and funding can matter a lot for always-in perp positions. 100% of equity per trade. The first 150 bars are warmup. The last 30% of the remaining bars are out-of-sample; each sample is run separately starting flat. In an ADX-filtered run, entries are skipped when `ADX(14) < 20`; an opposite cross in chop exits to flat.

Each cell: total return / max drawdown / trade count.

| Asset | Sample | Buy & hold | Baseline EMA 20/50 | + ADX(14) < 20 | Verdict |
|---|---|---:|---:|---:|---|
| BTC | full | +72.8% / DD 66.3% | +156.3% / DD 45.0% / 125 tr | +284.4% / DD 37.2% / 74 tr | helped (return and drawdown) |
| BTC | out-of-sample | -47.4% / DD 56.5% | +79.0% / DD 14.1% / 36 tr | +122.4% / DD 12.5% / 19 tr | helped (return and drawdown) |
| ETH | full | -12.5% / DD 73.4% | -6.8% / DD 61.9% / 139 tr | -27.7% / DD 59.4% / 70 tr | **hurt** return, slightly better drawdown |
| ETH | out-of-sample | -51.7% / DD 61.8% | -5.2% / DD 51.3% / 42 tr | +7.2% / DD 43.4% / 17 tr | helped (return and drawdown) |
| XAU | full | +17.2% / DD 38.0% | +13.7% / DD 19.8% / 59 tr | -0.7% / DD 25.5% / 37 tr | **hurt** (return and drawdown) |
| XAU | out-of-sample | -12.1% / DD 26.3% | -0.1% / DD 15.9% / 23 tr | -8.2% / DD 16.7% / 15 tr | **hurt** (return and drawdown) |

All filters and samples (total return only):

| Asset | Sample | Baseline | ADX < 20 | ADX < 25 | CI > 61.8 | BB width pctl < 20 |
|---|---|---:|---:|---:|---:|---:|
| BTC | full | +156.3% | +284.4% | +134.5% | +166.5% | +272.3% |
| BTC | in-sample | +45.9% | +72.9% | +93.8% | +45.9% | +85.2% |
| BTC | out-of-sample | +79.0% | +122.4% | +21.0% | +86.1% | +105.0% |
| ETH | full | -6.8% | -27.7% | +75.5% | -7.5% | -53.0% |
| ETH | in-sample | -1.4% | -32.6% | +8.1% | -7.3% | -42.4% |
| ETH | out-of-sample | -5.2% | +7.2% | +62.4% | +0.1% | -18.2% |
| XAU | full | +13.7% | -0.7% | -12.7% | +15.8% | +6.6% |
| XAU | in-sample | +13.4% | +8.1% | -11.4% | +15.5% | +16.1% |
| XAU | out-of-sample | -0.1% | -8.2% | -1.5% | -0.1% | -8.5% |

Samples: BTC and ETH have 7,199 bars (2023-08-25 to 2026-12-06), in-sample 2023-09-19 → 2025-12-19, out-of-sample 2025-12-19 → 2026-12-06. XAU-USDT-SWAP only listed on OKX in April 2025, so it has just 3,640 bars (2025-04-09 → 2026-12-06): in-sample 2025-05-04 → 2026-06-15, out-of-sample 2026-06-15 → 2026-12-06. Full per-filter metrics (win rate, profit factor, chop share) are in [`results/`](results/).

### What this does and does not show

* **BTC: the filter helped.** ADX(14) < 20 raised return and cut drawdown in-sample, out-of-sample and overall. ADX < 25 looked better in-sample and then lagged badly out-of-sample (+21% vs +79% baseline), a clear overfitting warning.
* **ETH and XAU: ADX < 20 did not help overall.** On ETH it cut full-sample return from -6.8% to -27.7% (it only helped in the last 30%). On XAU it hurt both full and out-of-sample. The 20 cutoff came from BTC's textbook default and was not tuned on ETH or XAU, so this is an honest transfer test, and it failed.
* On ETH the ADX < 25 cutoff looks great (+75.5%), but picking it after seeing ETH's results would just be overfitting the other way. It also lost on XAU (-12.7%). The cutoff that works is asset- and period-specific.
* The Choppiness Index (61.8) barely triggers on these markets and changes little. The bandwidth squeeze behaves like ADX < 20 (good on BTC, bad on ETH).
* So treat `chopfilter` as a **tool for testing a chop gate on your own strategy and market**, not as a free edge.

## Reproduce

```bash
pip install -e ".[examples]"
python examples/compare_assets.py --plot         # fetches OKX public candles, writes results/ and docs/equity_by_asset.png
python examples/compare_assets.py --inst BTC-USDT-SWAP --end ""   # one instrument, up to the latest bar
```

`examples/` also holds the little backtest engine (`engine.py`) and an OKX public-API fetcher with a local cache (`okx_data.py`). **Raw OKX candle data is not included in this repo** (OKX API terms): it is downloaded at runtime into the git-ignored `.cache/`. Re-running later or with a different `--end` will give different numbers than the table above, which uses data through 2026-12-06 20:00 UTC. Only aggregate results and charts are committed.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

44 tests: ADX against a plain-Python Wilder reference and against the [`ta`](https://github.com/bukosabino/ta) library (test-only dependency), Choppiness Index and Bollinger width against hand/loop references and known values, no-lookahead checks (append or corrupt future bars, earlier values unchanged), NaN warmup lengths, short, empty, flat and NaN-containing input, gating semantics, and the example engine's next-open fill and fee math.

## Limitations

* One simple trend system. The filter's value depends heavily on the strategy; the verdict table is for EMA 20/50 only.
* The cutoffs are textbook defaults and are not optimised; no walk-forward optimisation or multi-seed robustness was done.
* BTC dominates the "helped" story, and BTC's out-of-sample year (2026) was a strong downtrend that suited a long/short trend system. XAU has under two years of data on OKX.
* Funding rates and slippage are excluded. Always-in perp strategies pay or receive funding continuously.
* ADX is smoothed recursively, so the first `2n−1` bars are `NaN`; very short series return all-`NaN` rather than raising.
* Research code. Not financial advice, not a signal service. Past results do not predict future returns.

## Original study

The original BTC write-up charts, from the first release of this repo, are kept in `docs/`: [equity curve](docs/btc_equity_curve.png) and [price with chop periods shaded](docs/btc_price_chop_shading.png). The numbers in the BTC rows above reproduce that study exactly.

## License

MIT. Copyright (c) 2026 Enjo. See [LICENSE](LICENSE).

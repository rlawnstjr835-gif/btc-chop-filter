import numpy as np
import pandas as pd
import pytest

from chopfilter import adx, bb_width, bb_width_percentile, choppiness_index, true_range

from conftest import make_ohlc


# ---------------------------------------------------------------- reference impls
def adx_reference(df: pd.DataFrame, n: int = 14) -> np.ndarray:
    """Plain-python Wilder ADX, recursive RMA (alpha=1/n) seeded with the first value."""
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    size = len(df)
    a = 1.0 / n
    tr_s = pdm_s = mdm_s = dx_s = None
    out = np.full(size, np.nan)
    for i in range(size):
        if i == 0:
            tr, pdm, mdm = h[0] - l[0], 0.0, 0.0
        else:
            tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
            up, dn = h[i] - h[i - 1], l[i - 1] - l[i]
            pdm = up if (up > dn and up > 0) else 0.0
            mdm = dn if (dn > up and dn > 0) else 0.0
        if i == 0:
            tr_s, pdm_s, mdm_s = tr, pdm, mdm
        else:
            tr_s = a * tr + (1 - a) * tr_s
            pdm_s = a * pdm + (1 - a) * pdm_s
            mdm_s = a * mdm + (1 - a) * mdm_s
        pdi, mdi = 100 * pdm_s / tr_s, 100 * mdm_s / tr_s
        dx = 100 * abs(pdi - mdi) / (pdi + mdi) if (pdi + mdi) else np.nan
        if not np.isnan(dx):
            dx_s = dx if (dx_s is None or np.isnan(dx_s)) else a * dx + (1 - a) * dx_s
        out[i] = np.nan if dx_s is None else dx_s
    out[: 2 * n - 1] = np.nan
    return out


def ci_reference(df: pd.DataFrame, n: int = 14) -> np.ndarray:
    tr = true_range(df).to_numpy()
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    out = np.full(len(df), np.nan)
    for i in range(n - 1, len(df)):
        s = tr[i - n + 1 : i + 1].sum()
        rng = h[i - n + 1 : i + 1].max() - l[i - n + 1 : i + 1].min()
        out[i] = 100 * np.log10(s / rng) / np.log10(n)
    return out


# ---------------------------------------------------------------- correctness
def test_adx_matches_plain_python_reference(ohlc):
    got = adx(ohlc, 14).to_numpy()
    np.testing.assert_allclose(got, adx_reference(ohlc, 14), rtol=1e-9, equal_nan=True)


@pytest.mark.parametrize("n", [7, 14, 20])
def test_adx_reference_other_periods(ohlc, n):
    np.testing.assert_allclose(adx(ohlc, n).to_numpy(), adx_reference(ohlc, n), rtol=1e-9, equal_nan=True)


def test_adx_matches_ta_library_after_convergence(ohlc):
    """Cross-check against the `ta` package (test-only dependency).

    `ta` seeds its smoothing differently, so early bars differ; the recursions
    converge, so compare after a settling period.
    """
    ta_trend = pytest.importorskip("ta.trend")
    ref = ta_trend.ADXIndicator(ohlc["high"], ohlc["low"], ohlc["close"], window=14).adx()
    ours = adx(ohlc, 14)
    a, b = ours.iloc[200:], ref.iloc[200:]
    assert a.notna().all() and b.notna().all()
    assert np.abs(a - b).max() < 0.05  # ADX points


def test_adx_range_and_trend_vs_range_behaviour():
    n = 400
    idx = pd.RangeIndex(n)
    trend = pd.Series(np.linspace(100, 200, n))
    df_trend = pd.DataFrame({"high": trend + 0.5, "low": trend - 0.5, "close": trend}, index=idx)
    rng = pd.Series(100 + np.sin(np.arange(n) / 2.0))
    df_rng = pd.DataFrame({"high": rng + 0.5, "low": rng - 0.5, "close": rng}, index=idx)
    a_t, a_r = adx(df_trend).dropna(), adx(df_rng).dropna()
    assert ((a_t >= 0) & (a_t <= 100)).all()
    assert a_t.iloc[-1] > 40
    assert a_r.iloc[-1] < 20


def test_choppiness_index_matches_reference(ohlc):
    np.testing.assert_allclose(
        choppiness_index(ohlc, 14).to_numpy(), ci_reference(ohlc, 14), rtol=1e-9, equal_nan=True
    )


def test_choppiness_index_known_value():
    # every bar has TR = 2 and the 14-bar high-low range is exactly 2 -> CI = 100*log10(14)/log10(14) = 100
    n = 30
    df = pd.DataFrame({"high": [11.0] * n, "low": [9.0] * n, "close": [10.0] * n})
    assert choppiness_index(df, 14).dropna().round(9).eq(100.0).all()


def test_bb_width_known_value():
    close = pd.Series([1.0, 3.0] * 20)  # mean 2, population std 1 -> width = 2*2*1/2 = 2
    w = bb_width(close, n=20, k=2.0).dropna()
    np.testing.assert_allclose(w.to_numpy(), 2.0)


def test_bb_width_accepts_dataframe(ohlc):
    pd.testing.assert_series_equal(bb_width(ohlc), bb_width(ohlc["close"]))


def test_bb_width_percentile_matches_loop(ohlc):
    n, lookback = 20, 100
    w = bb_width(ohlc["close"], n).to_numpy()
    exp = np.full(len(w), np.nan)
    for i in range(len(w)):
        win = w[max(0, i - lookback + 1) : i + 1]
        if len(win) == lookback and not np.isnan(win).any():
            exp[i] = 100 * (win <= win[-1]).mean()
    got = bb_width_percentile(ohlc["close"], n, 2.0, lookback).to_numpy()
    np.testing.assert_allclose(got, exp, equal_nan=True)
    assert np.nanmin(got) > 0 and np.nanmax(got) <= 100


# ---------------------------------------------------------------- no lookahead
@pytest.mark.parametrize(
    "fn",
    [
        lambda d: adx(d, 14),
        lambda d: choppiness_index(d, 14),
        lambda d: bb_width(d["close"], 20),
        lambda d: bb_width_percentile(d["close"], 20, 2.0, 100),
    ],
    ids=["adx", "ci", "bbw", "bbw_pctl"],
)
def test_no_lookahead_appending_future_bars_changes_nothing(fn):
    full = make_ohlc(700, seed=3)
    for cut in (250, 400, 650):
        short = full.iloc[:cut]
        a, b = fn(short), fn(full).iloc[:cut]
        pd.testing.assert_series_equal(a, b, check_names=False, rtol=0, atol=1e-12)


def test_no_lookahead_future_edit_does_not_change_past():
    base = make_ohlc(500, seed=5)
    edited = base.copy()
    edited.iloc[300:, :] *= 1.5  # wreck the future
    for fn in (adx, choppiness_index):
        pd.testing.assert_series_equal(
            fn(base).iloc[:300], fn(edited).iloc[:300], check_names=False
        )


# ---------------------------------------------------------------- edge cases
def test_nan_warmup_lengths(ohlc):
    assert adx(ohlc, 14).iloc[:27].isna().all() and adx(ohlc, 14).iloc[27:].notna().all()
    assert choppiness_index(ohlc, 14).iloc[:13].isna().all() and choppiness_index(ohlc, 14).iloc[13:].notna().all()
    assert bb_width(ohlc["close"], 20).iloc[:19].isna().all() and bb_width(ohlc["close"], 20).iloc[19:].notna().all()
    p = bb_width_percentile(ohlc["close"], 20, 2.0, 100)
    assert p.iloc[:118].isna().all() and p.iloc[118:].notna().all()


@pytest.mark.parametrize("size", [0, 1, 5, 20])
def test_short_input_returns_all_nan_not_error(size):
    df = make_ohlc(40).iloc[:size]
    assert len(adx(df)) == size and adx(df).isna().all()
    assert len(choppiness_index(df, 30)) == size and choppiness_index(df, 30).isna().all()
    assert bb_width_percentile(df["close"]).isna().all()


def test_flat_prices_do_not_crash_or_inf():
    df = pd.DataFrame({"high": [10.0] * 80, "low": [10.0] * 80, "close": [10.0] * 80})
    assert not np.isinf(adx(df)).any()
    assert not np.isinf(choppiness_index(df)).any()


def test_nan_in_middle_does_not_leak_forward_in_rolling_indicators():
    df = make_ohlc(200)
    df.iloc[100, :] = np.nan
    assert choppiness_index(df, 14).iloc[100:114].isna().all()
    assert choppiness_index(df, 14).iloc[:100].notna().sum() == 100 - 13


def test_missing_columns_and_bad_params(ohlc):
    with pytest.raises(KeyError):
        adx(ohlc[["close"]])
    with pytest.raises(ValueError):
        adx(ohlc, 1)
    with pytest.raises(ValueError):
        bb_width_percentile(ohlc["close"], lookback=1)

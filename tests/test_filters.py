import numpy as np
import pandas as pd
import pytest

from chopfilter import ChopFilter, adx, choppiness_index, gate_entries, gate_position, is_choppy
from chopfilter.filters import indicator

from conftest import make_ohlc


def test_is_choppy_adx_default_matches_definition(ohlc):
    flag = is_choppy(ohlc)
    expect = (adx(ohlc, 14) < 20).fillna(False)
    assert flag.dtype == bool
    pd.testing.assert_series_equal(flag, expect, check_names=False)
    assert 0.05 < flag.mean() < 0.95  # synthetic data has both regimes


def test_is_choppy_ci_direction(ohlc):
    flag = is_choppy(ohlc, "ci", 61.8)
    expect = (choppiness_index(ohlc, 14) > 61.8).fillna(False)
    pd.testing.assert_series_equal(flag, expect, check_names=False)


def test_is_choppy_bbw_runs_and_warmup_is_not_choppy(ohlc):
    flag = is_choppy(ohlc, "bbw")
    assert not flag.iloc[:118].any()
    assert is_choppy(ohlc, "bbw", nan_is_choppy=True).iloc[:118].all()


def test_params_override(ohlc):
    a = is_choppy(ohlc, "adx", 20, n=7)
    assert not a.equals(is_choppy(ohlc, "adx", 20, n=14))
    assert indicator(ohlc, "adx", n=7).equals(adx(ohlc, 7))


def test_threshold_monotonic(ohlc):
    assert (is_choppy(ohlc, "adx", 15).sum() <= is_choppy(ohlc, "adx", 25).sum())


def test_unknown_method(ohlc):
    with pytest.raises(ValueError, match="unknown method"):
        is_choppy(ohlc, "nope")
    with pytest.raises(ValueError):
        ChopFilter("nope")


def test_chopfilter_class_equals_function(ohlc):
    cf = ChopFilter("adx", 25)
    pd.testing.assert_series_equal(cf(ohlc), is_choppy(ohlc, "adx", 25))
    sig = pd.Series(0, index=ohlc.index)
    sig.iloc[::10] = 1
    gated = cf.gate_entries(sig, ohlc)
    assert (gated[cf(ohlc)] == 0).all()


def test_is_choppy_no_lookahead():
    full = make_ohlc(600, seed=11)
    for method in ("adx", "ci", "bbw"):
        for cut in (300, 450):
            pd.testing.assert_series_equal(
                is_choppy(full.iloc[:cut], method), is_choppy(full, method).iloc[:cut]
            )


def test_is_choppy_short_input():
    df = make_ohlc(10)
    assert not is_choppy(df).any() and len(is_choppy(df)) == 10
    assert len(is_choppy(df.iloc[:0])) == 0


# ---------------------------------------------------------------- gating
def _s(values):
    return pd.Series(values, index=pd.RangeIndex(len(values)), dtype=float)


def test_gate_entries_zeroes_choppy_bars_only():
    sig = _s([0, 1, 0, -1, 1, 0])
    chop = pd.Series([False, True, False, False, True, False])
    out = gate_entries(sig, chop)
    assert out.tolist() == [0, 0, 0, -1, 0, 0]
    assert sig.tolist() == [0, 1, 0, -1, 1, 0]  # input untouched


def test_gate_entries_index_mismatch():
    with pytest.raises(ValueError):
        gate_entries(_s([1, 0]), pd.Series([False, False, False]))


def test_gate_position_semantics():
    #            long       flip->short(chop)  stay short   long again (chop) -> flat, then calm
    target = _s([1, 1, 1, -1, -1, -1, 1, 1, 1, 0, 0])
    chop = pd.Series([False] * 3 + [True] + [False] * 2 + [True] + [False] * 4)
    out = gate_position(target, chop, initial_position=0, prev_target=0)
    # bar0 target changes 0->1, calm: enter long. bar3 flip to short in chop: exit to flat,
    # skipped entry is not retried at bar4/5. bar6 long in chop: stays flat. bar9 target 0: flat.
    assert out.tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]


def test_gate_position_flip_when_calm_and_exit_always_allowed():
    target = _s([1, 1, -1, -1, 0, 0])
    chop = pd.Series([False, False, False, False, True, True])
    out = gate_position(target, chop, prev_target=1, initial_position=1)
    assert out.tolist() == [1, 1, -1, -1, 0, 0]


def test_gate_position_default_first_bar_is_unchanged():
    out = gate_position(_s([1, 1, 1]), pd.Series([False] * 3))
    assert out.tolist() == [0, 0, 0]  # no change seen yet -> hold initial flat


def test_gate_position_unfiltered_equals_target_when_never_choppy():
    rng = np.random.default_rng(0)
    target = _s(rng.choice([-1, 1], 200))
    out = gate_position(target, pd.Series([False] * 200), prev_target=target.iloc[0], initial_position=target.iloc[0])
    assert out.tolist() == target.tolist()


def test_gate_position_no_lookahead():
    full = make_ohlc(500, seed=2)
    raw = np.sign(full["close"].ewm(span=20, adjust=False).mean() - full["close"].ewm(span=50, adjust=False).mean())
    chop = is_choppy(full)
    a = gate_position(raw.iloc[:300], chop.iloc[:300])
    b = gate_position(raw, chop).iloc[:300]
    pd.testing.assert_series_equal(a, b)

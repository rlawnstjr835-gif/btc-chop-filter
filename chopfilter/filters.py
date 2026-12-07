"""Turn indicators into a boolean "market is choppy" flag, and gate strategies with it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .indicators import adx, bb_width_percentile, choppiness_index

__all__ = ["METHODS", "indicator", "is_choppy", "ChopFilter", "gate_entries", "gate_position"]

# method -> (indicator fn, comparison, default threshold, default kwargs)
# comparison "lt": choppy when value < threshold; "gt": choppy when value > threshold.
METHODS: dict[str, tuple[Callable[..., pd.Series], str, float, dict[str, Any]]] = {
    "adx": (adx, "lt", 20.0, {"n": 14}),
    "ci": (choppiness_index, "gt", 61.8, {"n": 14}),
    "bbw": (bb_width_percentile, "lt", 20.0, {"n": 20, "k": 2.0, "lookback": 100}),
}


def _spec(method: str):
    try:
        return METHODS[method]
    except KeyError:
        raise ValueError(f"unknown method {method!r}; choose one of {sorted(METHODS)}") from None


def indicator(df: pd.DataFrame, method: str = "adx", **params: Any) -> pd.Series:
    """Raw indicator series for ``method`` (``"adx"``, ``"ci"`` or ``"bbw"``)."""
    fn, _, _, defaults = _spec(method)
    kwargs = {**defaults, **params}
    arg = df["close"] if fn is bb_width_percentile else df
    return fn(arg, **kwargs)


def is_choppy(
    df: pd.DataFrame,
    method: str = "adx",
    threshold: float | None = None,
    *,
    nan_is_choppy: bool = False,
    **params: Any,
) -> pd.Series:
    """Boolean Series, ``True`` where bar ``t`` is flagged choppy using data up to ``t``.

    Methods and default thresholds:

    * ``"adx"``: ``ADX(14) < 20``
    * ``"ci"``: ``ChoppinessIndex(14) > 61.8``
    * ``"bbw"``: Bollinger bandwidth (20, 2) percentile over 100 bars ``< 20``

    ``params`` override indicator parameters (e.g. ``n=10``). During indicator
    warmup the value is ``NaN``; those bars are ``False`` (not choppy) unless
    ``nan_is_choppy=True``.
    """
    _, cmp, default_thr, _ = _spec(method)
    thr = default_thr if threshold is None else float(threshold)
    values = indicator(df, method, **params)
    flag = values < thr if cmp == "lt" else values > thr
    flag = flag.where(values.notna(), nan_is_choppy).astype(bool)
    flag.name = "choppy"
    return flag


@dataclass(frozen=True)
class ChopFilter:
    """Reusable chop filter. ``ChopFilter("adx", 20)(df)`` -> boolean Series."""

    method: str = "adx"
    threshold: float | None = None
    nan_is_choppy: bool = False
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _spec(self.method)

    def indicator(self, df: pd.DataFrame) -> pd.Series:
        return indicator(df, self.method, **self.params)

    def __call__(self, df: pd.DataFrame) -> pd.Series:
        return is_choppy(
            df, self.method, self.threshold, nan_is_choppy=self.nan_is_choppy, **self.params
        )

    def gate_entries(self, signal: pd.Series, df: pd.DataFrame) -> pd.Series:
        """Zero out entry ``signal`` values on choppy bars."""
        return gate_entries(signal, self(df))

    def gate_position(self, target: pd.Series, df: pd.DataFrame, **kw: Any) -> pd.Series:
        """Filter a target-position series; see :func:`gate_position`."""
        return gate_position(target, self(df), **kw)


def gate_entries(signal: pd.Series, choppy: pd.Series) -> pd.Series:
    """Drop entry signals that fire on choppy bars.

    ``signal`` holds event values (``+1`` long entry, ``-1`` short entry, ``0``
    nothing). Returns a copy with entries on choppy bars set to ``0``. Both
    inputs must share an index; ``choppy`` at ``t`` must come from data ``<= t``.
    """
    if not signal.index.equals(choppy.index):
        raise ValueError("signal and choppy must share the same index")
    return signal.where(~choppy.astype(bool), 0)


def gate_position(
    target: pd.Series,
    choppy: pd.Series,
    *,
    prev_target: float | None = None,
    initial_position: int = 0,
) -> pd.Series:
    """Filter a desired-position series (``+1`` / ``-1`` / ``0``) with a chop flag.

    A *new* desired side (target changed to a non-zero value) is only taken if
    the bar is not choppy. If it is choppy the result is flat (``0``): an
    opposite signal still exits an open trade, it just does not flip into chop.
    While the target is unchanged the previous gated position is held, so a
    skipped entry is not retried later in the same trend leg.

    ``prev_target`` is the target on the bar before the first one (use it when
    passing a slice); ``initial_position`` is the position held before the
    first bar. By default the first bar counts as "unchanged".
    """
    if not target.index.equals(choppy.index):
        raise ValueError("target and choppy must share the same index")
    tgt = target.to_numpy(dtype=float)
    chop = choppy.to_numpy(dtype=bool)
    out = np.zeros(len(tgt), dtype=float)
    held = float(initial_position)
    last_t = tgt[0] if (prev_target is None and len(tgt)) else prev_target
    for i, t in enumerate(tgt):
        if t != last_t:
            if t == 0 or chop[i]:
                held = 0.0
            else:
                held = t
        out[i] = held
        last_t = t
    return pd.Series(out, index=target.index, name="position")

"""Fetch OKX public candles at runtime and cache them locally.

OKX market data is *not* redistributed in this repository (see OKX API terms).
Candles are downloaded from the public, no-auth endpoints and cached in
``.cache/okx/`` (git-ignored) so repeated runs are fast.
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = "https://www.okx.com/api/v5/market"
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "okx"


def _get(url: str, retries: int = 6) -> list[list[str]]:
    req = urllib.request.Request(url, headers={"User-Agent": "chopfilter-examples/0.1"})
    last: Exception | None = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                body = json.loads(resp.read().decode())
            if body.get("code") != "0":
                raise RuntimeError(f"OKX error: {body}")
            return body["data"]
        except Exception as e:  # noqa: BLE001 - retry on any network/API hiccup
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"OKX request failed after {retries} tries: {last}")


def _ms(ts: str | pd.Timestamp) -> int:
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return int(t.timestamp() * 1000)


def fetch_candles(inst: str, bar: str = "4H", start: str | None = None, end: str | None = None,
                  refresh: bool = False) -> pd.DataFrame:
    """Confirmed OHLCV candles for ``inst`` between ``start`` and ``end`` (inclusive, UTC).

    Returns a DataFrame with a UTC ``timestamp`` column and float open/high/low/close/volume,
    oldest first, RangeIndex. Fewer bars than requested are returned if the instrument's
    history is shorter (e.g. recently listed contracts).
    """
    start_ms = _ms(start) if start else 0
    end_ms = _ms(end) if end else None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{inst}_{bar}.csv"

    rows: dict[int, list[str]] = {}
    if cache.exists() and not refresh:
        for line in cache.read_text().splitlines()[1:]:
            r = line.split(",")
            rows[int(r[0])] = r
    exhausted = cache.with_suffix(".exhausted")  # marker: history was fetched back to listing
    cached_ok = bool(rows) and end_ms is not None and max(rows) >= end_ms and (
        min(rows) <= start_ms or exhausted.exists()
    )
    if not cached_ok:
        rows = {}
        after = str(end_ms + 1) if end_ms is not None else None
        if end_ms is None:
            for r in _get(f"{BASE}/candles?instId={inst}&bar={bar}&limit=300"):
                rows[int(r[0])] = r
            after = str(min(rows))
        while True:
            data = _get(f"{BASE}/history-candles?instId={inst}&bar={bar}&limit=100&after={after}")
            if not data:
                exhausted.touch()
                break
            for r in data:
                rows[int(r[0])] = r
            oldest = min(int(r[0]) for r in data)
            after = str(oldest)
            if oldest <= start_ms:
                break
            time.sleep(0.15)
        with cache.open("w") as f:
            f.write("ts,open,high,low,close,volume,vol_ccy,vol_ccy_quote,confirm\n")
            for k in sorted(rows):
                f.write(",".join(rows[k]) + "\n")

    sel = [r for k, r in sorted(rows.items()) if r[8] == "1" and k >= start_ms and (end_ms is None or k <= end_ms)]
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([int(r[0]) for r in sel], unit="ms", utc=True),
            "open": [float(r[1]) for r in sel],
            "high": [float(r[2]) for r in sel],
            "low": [float(r[3]) for r in sel],
            "close": [float(r[4]) for r in sel],
            "volume": [float(r[5]) for r in sel],
        }
    )
    if df.empty:
        raise RuntimeError(f"no candles returned for {inst}")
    return df


def describe(df: pd.DataFrame) -> dict:
    """Small summary incl. gaps (missing 4H slots, e.g. weekend closures on gold)."""
    step = df["timestamp"].diff().dropna()
    nominal = step.mode().iloc[0]
    return {
        "bars": int(len(df)),
        "start_utc": str(df["timestamp"].iloc[0]),
        "end_utc": str(df["timestamp"].iloc[-1]),
        "missing_slots": int(((step / nominal).round() - 1).clip(lower=0).sum()),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

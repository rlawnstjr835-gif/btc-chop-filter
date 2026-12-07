#!/usr/bin/env python3
"""Fetch BTC-USDT-SWAP 4H candles from OKX public API, with retries."""
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "btc_usdt_swap_4h.csv"
META = ROOT / "data_meta.json"
INST = "BTC-USDT-SWAP"
BAR = "4H"
LIMIT = 300
TARGET = 7000
HISTORY = "https://www.okx.com/api/v5/market/history-candles"
RECENT = "https://www.okx.com/api/v5/market/candles"

def fetch(url, retries=6):
    req = urllib.request.Request(url, headers={"User-Agent": "btc-chop-filter/1.0"})
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                body = json.loads(resp.read().decode())
            if body.get("code") != "0":
                raise RuntimeError(f"OKX error: {body}")
            return body["data"]
        except Exception as e:
            last = e
            wait = 2 * (i + 1)
            print(f"retry {i+1}/{retries} after {type(e).__name__}: {e}; sleep {wait}s")
            time.sleep(wait)
    raise last

def page(base, after=None):
    url = f"{base}?instId={INST}&bar={BAR}&limit={LIMIT}"
    if after is not None:
        url += f"&after={after}"
    return fetch(url)

all_rows = {}

# recent first (includes latest confirmed/unconfirmed)
recent = page(RECENT)
print(f"recent batch: {len(recent)}")
for r in recent:
    all_rows[r[0]] = r

after = None
# start history pagination from newest
stall = 0
while len(all_rows) < TARGET and stall < 3:
    try:
        data = page(HISTORY, after)
    except Exception as e:
        print(f"giving up this page: {e}")
        stall += 1
        time.sleep(3)
        continue
    if not data:
        print("no more data")
        break
    new = 0
    for row in data:
        if row[0] not in all_rows:
            all_rows[row[0]] = row
            new += 1
    oldest = min(int(r[0]) for r in data)
    after = oldest
    ts = datetime.fromtimestamp(oldest/1000, tz=timezone.utc).isoformat()
    print(f"fetched {len(data)} (new={new}), total={len(all_rows)}, oldest={ts}")
    if new == 0:
        stall += 1
    else:
        stall = 0
    if len(data) < LIMIT:
        print("short page, likely end of history")
        break
    time.sleep(0.2)

rows = list(all_rows.values())
# keep confirmed only (confirm==1); drop in-progress bar
rows = [r for r in rows if r[8] == "1"]
rows.sort(key=lambda r: int(r[0]))
print(f"confirmed bars: {len(rows)}")
if len(rows) < 1000:
    raise SystemExit("too little data")

with open(OUT, "w") as f:
    f.write("ts,open,high,low,close,volume,vol_ccy,vol_ccy_quote,confirm\n")
    for r in rows:
        f.write(",".join(r) + "\n")

first = datetime.fromtimestamp(int(rows[0][0])/1000, tz=timezone.utc)
last = datetime.fromtimestamp(int(rows[-1][0])/1000, tz=timezone.utc)
meta = {
    "source": "OKX public API /api/v5/market/history-candles + /api/v5/market/candles",
    "instrument": INST,
    "timeframe": BAR,
    "bars": len(rows),
    "start_utc": first.isoformat(),
    "end_utc": last.isoformat(),
    "csv": str(OUT),
}
with open(META, "w") as f:
    json.dump(meta, f, indent=2)
print(f"wrote {OUT}")
print(json.dumps(meta, indent=2))

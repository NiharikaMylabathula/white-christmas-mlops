"""Kalshi market prices: the BENCHMARK only. Never used as a model feature.

Public market data, no login needed.
"""
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from snowcast.config import RAW, load_config

BASE = "https://api.elections.kalshi.com/trade-api/v2"
ATTEMPTS = 5   # per series; Kalshi answers 429 (too many requests) to shared CI addresses
WAIT = 5       # seconds, doubled after every refusal (or Kalshi's own Retry-After)
PAUSE = 1.0    # seconds between series, to stay under the rate limit


def _price(market: dict, key: str) -> float | None:
    """Prices come either as cents (yes_bid) or dollars (yes_bid_dollars). Return 0-1."""
    if market.get(f"{key}_dollars") not in (None, ""):
        return float(market[f"{key}_dollars"])
    if market.get(key) is not None:
        return float(market[key]) / 100
    return None


def fetch_series(series_ticker: str) -> list[dict]:
    """GET one series, backing off and retrying when Kalshi says 429 or has a server error."""
    for attempt in range(1, ATTEMPTS + 1):
        r = requests.get(f"{BASE}/markets", params={"series_ticker": series_ticker, "limit": 100}, timeout=30)
        if (r.status_code == 429 or r.status_code >= 500) and attempt < ATTEMPTS:
            try:
                wait = float(r.headers.get("Retry-After", ""))
            except ValueError:
                wait = WAIT * 2 ** (attempt - 1)
            print(f"  {series_ticker}: HTTP {r.status_code}, retry {attempt}/{ATTEMPTS - 1} in {wait:.0f}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json().get("markets", [])
    return []


def snapshot() -> tuple[pd.DataFrame, list[str]]:
    """Returns (prices, series that could not be fetched). One bad series never loses the others."""
    _, stations = load_config()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, failed = [], []
    for i, s in enumerate(stations):
        if not s.kalshi_series:
            continue
        if i:
            time.sleep(PAUSE)
        try:
            markets = fetch_series(s.kalshi_series)
        except requests.exceptions.RequestException as e:
            print(f"WARNING: Kalshi {s.kalshi_series} failed ({type(e).__name__}: {e})")
            failed.append(s.kalshi_series)
            continue
        for m in markets:
            bid, ask = _price(m, "yes_bid"), _price(m, "yes_ask")
            mid = (bid + ask) / 2 if bid is not None and ask is not None else _price(m, "last_price")
            rows.append(dict(fetched_at=now, code=s.code, ticker=m.get("ticker"), status=m.get("status"),
                             yes_bid=bid, yes_ask=ask, market_prob=mid))
    return pd.DataFrame(rows), failed


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    df, failed = snapshot()
    if failed:
        print(f"WARNING: no prices today for: {', '.join(failed)}")
    if df.empty:
        print("ERROR: no Kalshi prices at all this run")
        return 1
    path = RAW / "kalshi_prices.csv"
    df.to_csv(path, mode="a", header=not path.exists(), index=False)  # append = price history
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

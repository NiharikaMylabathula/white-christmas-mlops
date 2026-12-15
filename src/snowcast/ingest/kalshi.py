"""Kalshi market prices: the BENCHMARK only. Never used as a model feature.

Public market data, no login needed.
"""
from datetime import datetime, timezone

import pandas as pd
import requests

from snowcast.config import RAW, load_config

BASE = "https://api.elections.kalshi.com/trade-api/v2"


def _price(market: dict, key: str) -> float | None:
    """Prices come either as cents (yes_bid) or dollars (yes_bid_dollars). Return 0-1."""
    if market.get(f"{key}_dollars") not in (None, ""):
        return float(market[f"{key}_dollars"])
    if market.get(key) is not None:
        return float(market[key]) / 100
    return None


def fetch_series(series_ticker: str) -> list[dict]:
    r = requests.get(f"{BASE}/markets", params={"series_ticker": series_ticker, "limit": 100}, timeout=30)
    r.raise_for_status()
    return r.json().get("markets", [])


def snapshot() -> pd.DataFrame:
    _, stations = load_config()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for s in stations:
        if not s.kalshi_series:
            continue
        for m in fetch_series(s.kalshi_series):
            bid, ask = _price(m, "yes_bid"), _price(m, "yes_ask")
            mid = (bid + ask) / 2 if bid is not None and ask is not None else _price(m, "last_price")
            rows.append(dict(fetched_at=now, code=s.code, ticker=m.get("ticker"), status=m.get("status"),
                             yes_bid=bid, yes_ask=ask, market_prob=mid))
    return pd.DataFrame(rows)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    df = snapshot()
    path = RAW / "kalshi_prices.csv"
    df.to_csv(path, mode="a", header=not path.exists(), index=False)  # append = price history
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

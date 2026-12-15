import pandas as pd

from snowcast.baseline import christmas_rate
from snowcast.labels import add_labels


def test_christmas_rate_window_and_exact_day():
    dates = pd.date_range("2000-12-15", "2001-01-05")
    df = pd.DataFrame({"DATE": dates.strftime("%Y-%m-%d"), "SNOW": 0, "SNOW_ATTRIBUTES": ",,W,"})
    df.loc[df["DATE"] == "2000-12-25", "SNOW_ATTRIBUTES"] = "T,,W,"  # trace on Christmas
    r = christmas_rate(add_labels(df), years=(2000, 2000))
    assert r["dec25_rate"] == 1.0 and r["dec25_n"] == 1
    assert r["window_n"] == 15  # Dec 18, 2000 - Jan 1, 2001 (same Christmas season)
    assert abs(r["window_rate"] - 1 / 15) < 1e-9


def test_kalshi_price_parsing():
    from snowcast.ingest.kalshi import _price
    assert _price({"yes_bid": 34}, "yes_bid") == 0.34
    assert _price({"yes_bid_dollars": "0.3400"}, "yes_bid") == 0.34
    assert _price({}, "yes_bid") is None

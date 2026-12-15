"""Open-Meteo forecasts (model features). No API key needed.

- fetch_forecast: today's forecast, for live scoring.
- fetch_previous_runs: what the forecast said 1..7 days ahead, for training.
  Training and serving use the SAME variables, so there's no train/serve skew.

Previous-runs requests are split into one request per winter (Nov 1 - Mar 31) and retried,
because one giant multi-year request times out.
"""
import time
from datetime import date, timedelta

import pandas as pd
import requests

from snowcast.config import RAW, load_config

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARS = ["snowfall", "precipitation", "temperature_2m"]
LEADS = range(1, 8)
TIMEOUT = (10, 90)  # connect, read (seconds)
RETRIES = 3


def _sum(s: pd.Series) -> float:
    return s.sum(min_count=1)  # an all-missing day stays NaN instead of silently becoming 0


_sum.__name__ = "sum"


def _daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly local-time values to the local calendar day (Kalshi's day)."""
    hourly = hourly.copy()
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.date
    agg = {}
    for col in hourly.columns:
        if col.startswith(("snowfall", "precipitation")):
            agg[col] = [_sum]
        elif col.startswith("temperature_2m"):
            agg[col] = ["min", "max"]
    daily = hourly.groupby("date").agg(agg)
    daily.columns = ["_".join(c) if isinstance(c, tuple) else c for c in daily.columns]
    return daily.reset_index()


def _get(url: str, params: dict) -> dict | None:
    """GET with retries. Returns None (and says why) if the API rejects the request."""
    for attempt in range(1, RETRIES + 1):
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT)
        except requests.exceptions.RequestException as e:
            print(f"    attempt {attempt}/{RETRIES} failed: {type(e).__name__}")
            time.sleep(5 * attempt)
            continue
        if r.status_code == 400:  # e.g. dates outside the archive: don't retry
            print(f"    API said 400: {r.text[:200]}")
            return None
        if r.status_code == 429 or r.status_code >= 500:
            print(f"    attempt {attempt}/{RETRIES}: HTTP {r.status_code}")
            time.sleep(10 * attempt)
            continue
        r.raise_for_status()
        return r.json()
    print("    giving up on this request")
    return None


def fetch_forecast(lat: float, lon: float, tz: str, days: int = 16) -> pd.DataFrame:
    params = {"latitude": lat, "longitude": lon, "timezone": tz,
              "hourly": ",".join(VARS), "forecast_days": days}
    data = _get(FORECAST_URL, params)
    if data is None:
        raise RuntimeError("Open-Meteo forecast request failed")
    return _daily(pd.DataFrame(data["hourly"]))


def season_chunks(start: str, end: str) -> list[tuple[str, str]]:
    """One (Nov 1 - Mar 31) window per winter, clipped to [start, end]."""
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    chunks = []
    for year in range(s.year - 1, e.year + 1):
        a, b = max(date(year, 11, 1), s), min(date(year + 1, 3, 31), e)
        if a <= b:
            chunks.append((a.isoformat(), b.isoformat()))
    return chunks


def fetch_previous_runs(lat: float, lon: float, tz: str, start: str, end: str) -> pd.DataFrame:
    hourly_vars = [f"{v}_previous_day{d}" for v in VARS for d in LEADS]
    frames = []
    for a, b in season_chunks(start, end):
        params = {"latitude": lat, "longitude": lon, "timezone": tz,
                  "hourly": ",".join(hourly_vars), "start_date": a, "end_date": b}
        data = _get(PREVIOUS_RUNS_URL, params)
        if data is None:
            print(f"    skipped {a} -> {b}")
            continue
        daily = _daily(pd.DataFrame(data["hourly"]))
        daily = daily.dropna(how="all", subset=[c for c in daily if c != "date"])
        frames.append(daily)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates("date")


def main(start: str = "2023-11-01", end: str | None = None) -> None:
    end = end or (date.today() - timedelta(days=1)).isoformat()
    _, stations = load_config()
    RAW.mkdir(parents=True, exist_ok=True)
    for s in stations:
        print(f"{s.code}: fetching archived forecasts {start} -> {end}")
        df = fetch_previous_runs(s.lat, s.lon, s.tz, start, end)
        if df.empty:
            print(f"{s.code}: NO DATA returned")
            continue
        df.to_csv(RAW / f"prevruns_{s.code}.csv", index=False)
        print(f"{s.code}: {len(df):,} days ({df['date'].min()} -> {df['date'].max()})")


if __name__ == "__main__":
    main()

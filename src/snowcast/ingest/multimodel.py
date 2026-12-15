"""Archived 1-7 day snowfall forecasts from several independent weather models (for step 2).

Each model is requested on its own, so we never depend on how Open-Meteo suffixes columns in
multi-model responses. Missing hours stay missing (never turned into zero snow).
"""
import time

import numpy as np
import pandas as pd

from snowcast.config import RAW, load_config
from snowcast.ingest.openmeteo import FORECAST_URL, LEADS, PREVIOUS_RUNS_URL, _get, season_chunks

MODELS = {"icon": "icon_seamless", "gem": "gem_seamless", "ukmo": "ukmo_seamless",
          "mf": "meteofrance_seamless"}
START = "2024-01-01"  # the probe showed these models have no archive before roughly Jan 2024


def _lead_column(hourly: dict, lead: int):
    for key, values in hourly.items():
        if key.startswith(f"snowfall_previous_day{lead}"):
            return values
    return None


def fetch_model(lat: float, lon: float, tz: str, model: str, start: str, end: str, get=_get) -> pd.DataFrame:
    frames = []
    for a, b in season_chunks(start, end):
        params = {"latitude": lat, "longitude": lon, "timezone": tz, "models": model,
                  "hourly": ",".join(f"snowfall_previous_day{lead}" for lead in LEADS),
                  "start_date": a, "end_date": b}
        data = get(PREVIOUS_RUNS_URL, params)
        if data is None:
            continue
        h = data["hourly"]
        hourly = pd.DataFrame({"time": h["time"]})
        for lead in LEADS:
            col = _lead_column(h, lead)
            hourly[f"d{lead}"] = col if col is not None else np.nan
        hourly["date"] = pd.to_datetime(hourly["time"]).dt.date
        frames.append(hourly.drop(columns="time").groupby("date").sum(min_count=1).reset_index())
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates("date")


def fetch_live(lat: float, lon: float, tz: str, get=_get, days: int = 16) -> pd.DataFrame:
    """Today's forecast snowfall per model, one row per local day: columns date, snow_icon, ...
    A model that fails stays NaN; the champion then falls back to a simpler model."""
    out = None
    for short, model in MODELS.items():
        params = {"latitude": lat, "longitude": lon, "timezone": tz, "models": model,
                  "daily": "snowfall_sum", "forecast_days": days}
        data = get(FORECAST_URL, params)
        col = pd.DataFrame(columns=["date", f"snow_{short}"])
        if data is not None and "daily" in data:
            d = data["daily"]
            key = next((k for k in d if k.startswith("snowfall_sum")), None)
            if key is not None:
                col = pd.DataFrame({"date": pd.to_datetime(d["time"]).date, f"snow_{short}": d[key]})
        out = col if out is None else out.merge(col, on="date", how="outer")
    return out


def main(start: str = START, end: str | None = None) -> None:
    end = end or (pd.Timestamp.today() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    _, stations = load_config()
    RAW.mkdir(parents=True, exist_ok=True)
    for s in stations:
        merged = None
        notes = []
        for short, model in MODELS.items():
            df = fetch_model(s.lat, s.lon, s.tz, model, start, end)
            if df.empty:
                notes.append(f"{short}: NO DATA")
                continue
            df = df.rename(columns={f"d{lead}": f"{short}_d{lead}" for lead in LEADS})
            merged = df if merged is None else merged.merge(df, on="date", how="outer")
            notes.append(f"{short}: {df[f'{short}_d1'].notna().mean():.0%} filled")
            time.sleep(0.3)
        if merged is None:
            print(f"{s.code}: nothing returned")
            continue
        merged.to_csv(RAW / f"multimodel_{s.code}.csv", index=False)
        print(f"{s.code}: {len(merged):,} days | " + ", ".join(notes))


if __name__ == "__main__":
    main()

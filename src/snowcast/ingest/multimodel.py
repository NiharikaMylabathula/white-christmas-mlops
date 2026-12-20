"""Archived 1-7 day snowfall forecasts from several independent weather models (for step 2).

Each model is requested on its own, so we never depend on how Open-Meteo suffixes columns in
multi-model responses. Missing hours stay missing (never turned into zero snow).
"""
import sys
import time

import numpy as np
import pandas as pd

from snowcast.config import RAW, load_config
from snowcast.ingest.openmeteo import (
    FORECAST_URL,
    LEADS,
    LIVE_TIMEOUT,
    PREVIOUS_RUNS_URL,
    _get,
    cli_args,
    is_fresh,
    merge_tail,
    read_existing,
    run_chunks,
    tail_start,
)

MODELS = {"icon": "icon_seamless", "gem": "gem_seamless", "ukmo": "ukmo_seamless",
          "mf": "meteofrance_seamless"}
START = "2024-01-01"  # the probe showed these models have no archive before roughly Jan 2024


def _lead_column(hourly: dict, lead: int):
    for key, values in hourly.items():
        if key.startswith(f"snowfall_previous_day{lead}"):
            return values
    return None


def fetch_model(lat: float, lon: float, tz: str, model: str, start: str, end: str, get=_get) -> pd.DataFrame:
    """df.attrs["missing"] lists winters that could not be fetched."""
    def one(a: str, b: str):
        params = {"latitude": lat, "longitude": lon, "timezone": tz, "models": model,
                  "hourly": ",".join(f"snowfall_previous_day{lead}" for lead in LEADS),
                  "start_date": a, "end_date": b}
        data = get(PREVIOUS_RUNS_URL, params)
        if data is None:
            return None
        h = data["hourly"]
        hourly = pd.DataFrame({"time": h["time"]})
        for lead in LEADS:
            col = _lead_column(h, lead)
            hourly[f"d{lead}"] = col if col is not None else np.nan
        hourly["date"] = pd.to_datetime(hourly["time"]).dt.date
        return hourly.drop(columns="time").groupby("date").sum(min_count=1).reset_index()

    frames, missing = run_chunks(one, start, end)
    df = (pd.concat(frames, ignore_index=True).drop_duplicates("date")
          if frames else pd.DataFrame())
    df.attrs["missing"] = missing
    return df


LIVE_ROUNDS = 3   # a model that did not answer is asked again in later rounds
LIVE_WAIT = 15    # seconds between rounds


def fetch_live(lat: float, lon: float, tz: str, get=_get, days: int = 9,
               rounds: int | None = None, wait: float | None = None) -> pd.DataFrame:
    """Today's forecast snowfall per model, one row per local day: columns date, snow_icon, ...
    A model that never answers stays NaN (the champion then copes or falls back to a simpler model).
    If NO model answers, raise, so the caller retries the whole station instead of publishing nothing."""
    rounds = LIVE_ROUNDS if rounds is None else rounds
    wait = LIVE_WAIT if wait is None else wait
    cols = {}
    for rnd in range(1, rounds + 1):
        for short, model in MODELS.items():
            if short in cols:
                continue
            params = {"latitude": lat, "longitude": lon, "timezone": tz, "models": model,
                      "daily": "snowfall_sum", "forecast_days": days}
            if get is _get:
                data = get(FORECAST_URL, params, timeout=LIVE_TIMEOUT)
            else:
                data = get(FORECAST_URL, params)
            if data is not None and "daily" in data:
                d = data["daily"]
                key = next((k for k in d if k.startswith("snowfall_sum")), None)
                if key is not None:
                    cols[short] = pd.DataFrame(
                        {"date": pd.to_datetime(d["time"]).date, f"snow_{short}": d[key]})
        if len(cols) == len(MODELS):
            break
        if rnd < rounds and wait:
            time.sleep(wait)
    if not cols:
        raise RuntimeError("Open-Meteo multi-model request failed for every model")
    out = None
    for short in MODELS:
        col = cols.get(short, pd.DataFrame(columns=["date", f"snow_{short}"]))
        out = col if out is None else out.merge(col, on="date", how="outer")
    return out


def main(start: str = START, end: str | None = None,
         strict: bool = False, resume: bool = False, incremental: bool = False) -> int:
    end = end or (pd.Timestamp.today() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    _, stations = load_config()
    RAW.mkdir(parents=True, exist_ok=True)
    problems = []
    for s in stations:
        path = RAW / f"multimodel_{s.code}.csv"
        if (resume or incremental) and is_fresh(path, end):
            print(f"{s.code}: already fetched, skipping")
            continue
        existing = read_existing(path) if incremental else None
        first = tail_start(existing, start) if existing is not None else None
        if first:
            print(f"{s.code}: only the newest days ({first} -> {end}); older ones come from the saved file")
        merged, notes, bad = None, [], False
        for short, model in MODELS.items():
            df = fetch_model(s.lat, s.lon, s.tz, model, first or start, end)
            if df.attrs.get("missing") or df.empty:
                bad = True
                problems.append(f"{s.code}/{short}: " + ("NO DATA" if df.empty
                                                         else f"missing {df.attrs['missing']}"))
            if df.empty:
                notes.append(f"{short}: NO DATA")
                continue
            df = df.rename(columns={f"d{lead}": f"{short}_d{lead}" for lead in LEADS})
            merged = df if merged is None else merged.merge(df, on="date", how="outer")
            notes.append(f"{short}: {df[f'{short}_d1'].notna().mean():.0%} filled")
            time.sleep(0.3)
        if merged is None or (bad and strict):
            print(f"{s.code}: not saved ({'; '.join(notes)})")
            continue
        if first:
            merged = merge_tail(existing, merged)
        merged.to_csv(path, index=False)
        print(f"{s.code}: {len(merged):,} days | " + ", ".join(notes))
    if problems:
        print("\nINCOMPLETE DATA:\n  " + "\n  ".join(problems))
        return 1 if strict else 0
    return 0


if __name__ == "__main__":
    a = cli_args()
    sys.exit(main(strict=a.strict, resume=a.resume, incremental=a.incremental))

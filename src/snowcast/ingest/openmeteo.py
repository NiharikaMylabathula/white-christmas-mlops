"""Open-Meteo forecasts (model features). No API key needed.

- fetch_forecast: today's forecast, for live scoring.
- fetch_previous_runs: what the forecast said 1..7 days ahead, for training.
  Training and serving use the SAME variables, so there's no train/serve skew.

Previous-runs requests are split into one request per winter (Nov 1 - Mar 31) and retried,
because one giant multi-year request times out. A winter that still fails after every retry
is reported as missing (df.attrs["missing"]); with --strict the run fails instead of training
on data with holes. With --incremental, files from an earlier run are kept and only the newest
days are downloaded: archived forecasts for past winters never change, so re-fetching them is waste.
(--resume only skips stations that are already up to date.)
"""
import argparse
import sys
import time
from datetime import date, timedelta

import pandas as pd
import requests

from snowcast.config import RAW, load_config

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARS = ["snowfall", "precipitation", "temperature_2m"]
LEADS = range(1, 8)
TIMEOUT = (10, 180)  # connect, read (seconds); CI runners get slow answers from Open-Meteo
RETRIES = 3
LIVE_TIMEOUT = (10, 40)  # live forecast is a small request: if it hangs, retry, don't wait 3 minutes
PAUSE = 0.5          # seconds between successful requests, to stay polite
PASSES = 3           # chunks that failed all retries get this many whole passes
COOLDOWN = 60        # seconds to wait between passes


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


def _get(url: str, params: dict, timeout: tuple | None = None) -> dict | None:
    """GET with retries. Returns None (and says why) if the API rejects the request."""
    for attempt in range(1, RETRIES + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout or TIMEOUT)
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
        time.sleep(PAUSE)
        return r.json()
    print("    giving up on this request")
    return None


def fetch_forecast(lat: float, lon: float, tz: str, days: int = 9) -> pd.DataFrame:
    """Live scoring never looks past lead 7, so ask for 9 days: smaller, faster, fewer timeouts."""
    params = {"latitude": lat, "longitude": lon, "timezone": tz,
              "hourly": ",".join(VARS), "forecast_days": days}
    data = _get(FORECAST_URL, params, timeout=LIVE_TIMEOUT)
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


def run_chunks(do_chunk, start: str, end: str, passes: int | None = None):
    """Run do_chunk(a, b) for every winter. A chunk that returns None is retried in later
    passes (after a cool-down). Returns (results, still_missing_chunks)."""
    passes = passes or PASSES
    pending, results = season_chunks(start, end), []
    for n in range(1, passes + 1):
        failed = []
        for a, b in pending:
            res = do_chunk(a, b)
            if res is None:
                failed.append((a, b))
            else:
                results.append(res)
        pending = failed
        if not pending:
            break
        print(f"    pass {n}/{passes}: {len(pending)} winter(s) still missing")
        if n < passes:
            time.sleep(COOLDOWN)
    return results, pending


def fetch_previous_runs(lat: float, lon: float, tz: str, start: str, end: str) -> pd.DataFrame:
    """Daily archived forecasts. df.attrs["missing"] lists winters that could not be fetched."""
    hourly_vars = [f"{v}_previous_day{d}" for v in VARS for d in LEADS]

    def one(a: str, b: str):
        params = {"latitude": lat, "longitude": lon, "timezone": tz,
                  "hourly": ",".join(hourly_vars), "start_date": a, "end_date": b}
        data = _get(PREVIOUS_RUNS_URL, params)
        if data is None:
            return None
        daily = _daily(pd.DataFrame(data["hourly"]))
        return daily.dropna(how="all", subset=[c for c in daily if c != "date"])

    frames, missing = run_chunks(one, start, end)
    df = (pd.concat(frames, ignore_index=True).drop_duplicates("date")
          if frames else pd.DataFrame())
    df.attrs["missing"] = missing
    return df


def is_fresh(path, end: str, slack_days: int = 3) -> bool:
    """True if a previously fetched file already reaches (almost) the end date."""
    if not path.exists():
        return False
    try:
        last = pd.to_datetime(pd.read_csv(path, usecols=["date"])["date"]).max()
    except (ValueError, KeyError, pd.errors.EmptyDataError):
        return False
    return last >= pd.Timestamp(end) - pd.Timedelta(days=slack_days)


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out


def tail_start(existing: pd.DataFrame, start: str, overlap_days: int = 7) -> str | None:
    """Where to resume downloading. None means the old file is unusable: fetch everything."""
    if existing is None or existing.empty or "date" not in existing:
        return None
    dates = pd.to_datetime(existing["date"])
    if dates.min() > pd.Timestamp(start) + pd.Timedelta(days=7):
        return None  # the old file does not reach back to the requested start
    return max((dates.max() - pd.Timedelta(days=overlap_days)).strftime("%Y-%m-%d"), start)


def merge_tail(existing: pd.DataFrame, tail: pd.DataFrame) -> pd.DataFrame:
    """Old rows plus the newly fetched ones; on overlapping days the new rows win."""
    both = pd.concat([_norm(existing), _norm(tail)], ignore_index=True)
    return both.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def read_existing(path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path) if path.exists() else None
    except (ValueError, pd.errors.EmptyDataError):
        return None


def main(start: str = "2023-11-01", end: str | None = None,
         strict: bool = False, resume: bool = False, incremental: bool = False) -> int:
    end = end or (date.today() - timedelta(days=1)).isoformat()
    _, stations = load_config()
    RAW.mkdir(parents=True, exist_ok=True)
    problems = []
    for s in stations:
        path = RAW / f"prevruns_{s.code}.csv"
        if (resume or incremental) and is_fresh(path, end):
            print(f"{s.code}: already fetched, skipping")
            continue
        existing = read_existing(path) if incremental else None
        first = tail_start(existing, start) if existing is not None else None
        print(f"{s.code}: fetching archived forecasts {first or start} -> {end}"
              + (" (only the newest days; older ones come from the saved file)" if first else ""))
        df = fetch_previous_runs(s.lat, s.lon, s.tz, first or start, end)
        missing = df.attrs.get("missing", [])
        if df.empty or missing:
            problems.append(f"{s.code}: " + ("NO DATA" if df.empty else f"missing {missing}"))
            if strict:  # never save a file with holes: it would look complete next time
                continue
        if df.empty:
            continue
        if first:
            df = merge_tail(existing, df)
        df.to_csv(path, index=False)
        print(f"{s.code}: {len(df):,} days ({df['date'].min()} -> {df['date'].max()})")
    if problems:
        print("\nINCOMPLETE DATA:\n  " + "\n  ".join(problems))
        return 1 if strict else 0
    return 0


def cli_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="fail (exit 1) if any winter is missing")
    ap.add_argument("--resume", action="store_true", help="skip stations that are already up to date")
    ap.add_argument("--incremental", action="store_true",
                    help="keep earlier files and download only the newest days")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = cli_args()
    sys.exit(main(strict=a.strict, resume=a.resume, incremental=a.incremental))

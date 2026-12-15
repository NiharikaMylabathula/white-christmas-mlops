"""Download NOAA GHCN-Daily station history (labels).

Uses NCEI's per-station CSV files, which include SNOW and SNOW_ATTRIBUTES columns.
"""
import io

import pandas as pd
import requests

from snowcast.config import RAW, load_config

URL = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{ghcn_id}.csv"


def fetch_station(ghcn_id: str, start: str = "1991-01-01") -> pd.DataFrame:
    resp = requests.get(URL.format(ghcn_id=ghcn_id), timeout=120)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
    keep = [c for c in ["DATE", "SNOW", "SNOW_ATTRIBUTES", "SNWD", "TMAX", "TMIN", "PRCP"] if c in df]
    df = df[keep]
    return df[df["DATE"] >= start]


def main() -> None:
    _, stations = load_config()
    RAW.mkdir(parents=True, exist_ok=True)
    for s in stations:
        df = fetch_station(s.ghcn_id)
        path = RAW / f"ghcn_{s.code}.csv"
        df.to_csv(path, index=False)
        print(f"{s.code}: {len(df):,} days -> {path.name}")


if __name__ == "__main__":
    main()

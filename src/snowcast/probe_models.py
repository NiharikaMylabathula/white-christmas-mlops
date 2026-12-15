"""Step 2 groundwork: which Open-Meteo models offer 1-day-ahead snowfall, and since when?

Makes tiny requests (2 weeks, 1 station) and prints how much of each variable comes back
non-empty. Run it, paste the table, and we decide which models are worth adding.
"""
import time

import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
CANDIDATES = [
    "ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_seamless", "icon_seamless",
    "gem_seamless", "ukmo_seamless", "meteofrance_seamless", "jma_seamless",
]
EPOCHS = [("2022-12-01", "2022-12-14"), ("2023-12-01", "2023-12-14"), ("2024-12-01", "2024-12-14")]
VARS = ["snowfall", "precipitation", "temperature_2m"]


def share_filled(values: list) -> float:
    return sum(v is not None for v in values) / len(values) if values else 0.0


def probe(model: str, start: str, end: str, get=requests.get) -> dict:
    params = {"latitude": 40.779, "longitude": -73.969, "timezone": "America/New_York",
              "hourly": ",".join(f"{v}_previous_day1" for v in VARS),
              "start_date": start, "end_date": end, "models": model}
    try:
        r = get(URL, params=params, timeout=(10, 60))
    except requests.exceptions.RequestException as e:
        return {"status": type(e).__name__}
    if r.status_code != 200:
        return {"status": f"HTTP {r.status_code} {r.text[:60]!r}"}
    hourly = r.json().get("hourly", {})
    out = {"status": "ok"}
    for v in VARS:
        cols = [c for c in hourly if c.startswith(f"{v}_previous_day1")]
        out[v] = share_filled(hourly[cols[0]]) if cols else 0.0
    return out


def main() -> None:
    print(f"{'model':<22}{'from':<12}{'snowfall':>9}{'precip':>8}{'temp':>7}  status")
    for model in CANDIDATES:
        for start, end in EPOCHS:
            res = probe(model, start, end)
            if res["status"] == "ok":
                print(f"{model:<22}{start:<12}{res['snowfall']:>9.0%}{res['precipitation']:>8.0%}"
                      f"{res['temperature_2m']:>7.0%}  ok")
            else:
                print(f"{model:<22}{start:<12}{'-':>9}{'-':>8}{'-':>7}  {res['status']}")
            time.sleep(0.4)


if __name__ == "__main__":
    main()

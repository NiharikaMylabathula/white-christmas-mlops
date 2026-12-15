"""Historical baseline: how often each station gets new snow (incl. trace) on Dec 25.

Uses a +/-7 day window around Christmas over 1991-2020 to smooth a small sample,
the same idea NOAA uses for its white-Christmas normals. This is the number every
model has to beat.
"""
import pandas as pd

from snowcast.config import PROCESSED, RAW, load_config
from snowcast.labels import add_labels


def christmas_rate(labeled: pd.DataFrame, years=(1991, 2020), window: int = 7) -> dict:
    df = labeled.dropna(subset=["snow"]).copy()
    d = pd.to_datetime(df["date"])
    # Early-January days belong to the previous year's Christmas season.
    season = d.dt.year - (d.dt.month == 1).astype(int)
    keep = (season >= years[0]) & (season <= years[1])
    df, d, season = df[keep], d[keep], season[keep]
    xmas = pd.to_datetime(season.astype(str) + "-12-25")
    in_window = (d - xmas).dt.days.abs() <= window
    exact = (d.dt.month == 12) & (d.dt.day == 25)
    return dict(
        window_rate=float(df.loc[in_window, "snow"].mean()),
        window_n=int(in_window.sum()),
        dec25_rate=float(df.loc[exact, "snow"].mean()),
        dec25_n=int(exact.sum()),
    )


PERIODS = {"rate_1991_2020": (1991, 2020), "rate_2006_2025": (2006, 2025), "rate_2016_2025": (2016, 2025)}


def main() -> None:
    _, stations = load_config()
    rows = []
    for s in stations:
        labeled = add_labels(pd.read_csv(RAW / f"ghcn_{s.code}.csv", low_memory=False))
        row = {"code": s.code, "city": s.city}
        for name, years in PERIODS.items():
            row[name] = christmas_rate(labeled, years=years)["window_rate"]
        row["dec25_1991_2020"] = christmas_rate(labeled)["dec25_rate"]
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("rate_1991_2020", ascending=False)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED / "baseline.csv", index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.1%}"))


if __name__ == "__main__":
    main()

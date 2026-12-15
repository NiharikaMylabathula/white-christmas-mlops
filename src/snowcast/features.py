"""Build the training table: one row per (station, day, forecast lead time).

Each row says: "a forecast issued `lead` days before `date` said X; did it actually snow?"
Features come ONLY from weather data (the Kalshi price is never used here).
"""
import numpy as np
import pandas as pd

from snowcast.config import PROCESSED, RAW, load_config
from snowcast.labels import add_labels

LEADS = range(1, 8)
TRAILING_WINTERS = 15  # prior = climatology of the 15 winters BEFORE the one being predicted
FEATURES = ["x_prior", "x_snow", "x_any", "x_precip", "x_tmin", "x_tmax", "x_lead", "x_any_lead"]
FEATURES_EXTRA = [*FEATURES, "x_wetcold", "x_precip_cold", "x_marginal"]
MM_SHORT = ["icon", "gem", "ukmo", "mf"]
MM_FEATURES = ["mm_mean", "mm_spread", "mm_agree", "mm_max"]
_KEYS = [d.month * 100 + d.day for d in pd.date_range("2001-01-01", "2001-12-31")]


def date_key(dates: pd.Series) -> pd.Series:
    """MMDD as an int (Dec 25 -> 1225). Feb 29 is folded into Feb 28."""
    d = pd.to_datetime(dates)
    key = d.dt.month * 100 + d.dt.day
    return key.where(key != 229, 228)


def season(dates: pd.Series) -> pd.Series:
    """Winter label = the year the winter starts (Dec 2025 and Feb 2026 are both 2025)."""
    d = pd.to_datetime(dates)
    return d.dt.year - (d.dt.month <= 6).astype(int)


def climatology(labeled: pd.DataFrame, start="1991-01-01", end="2020-12-31", window: int = 7) -> pd.Series:
    """P(any snow) for each calendar day, smoothed over +/- `window` days (wraps around the year)."""
    df = labeled.dropna(subset=["snow"]).copy()
    d = pd.to_datetime(df["date"])
    df = df[(d >= start) & (d <= end)]
    freq = df.groupby(date_key(df["date"]))["snow"].mean().reindex(_KEYS)
    arr = freq.to_numpy(dtype=float)
    padded = np.concatenate([arr[-window:], arr, arr[:window]])
    smooth = [np.nanmean(padded[i : i + 2 * window + 1]) for i in range(len(arr))]
    return pd.Series(smooth, index=_KEYS)


def trailing_climatology(
    labeled: pd.DataFrame, season_year: int, winters: int = TRAILING_WINTERS
) -> pd.Series:
    """Climatology from the `winters` winters before winter `season_year` (never includes it)."""
    return climatology(labeled, start=f"{season_year - winters}-07-01", end=f"{season_year}-06-30")


def target_season() -> int:
    target, _ = load_config()
    t = pd.Timestamp(target)
    return int(t.year - (t.month <= 6))


def long_forecasts(fc: pd.DataFrame) -> pd.DataFrame:
    """Wide archive (one column per variable and lead) -> one row per (date, lead)."""
    parts = []
    for lead in LEADS:
        cols = {
            f"snowfall_previous_day{lead}_sum": "fc_snow",
            f"precipitation_previous_day{lead}_sum": "fc_precip",
            f"temperature_2m_previous_day{lead}_min": "fc_tmin",
            f"temperature_2m_previous_day{lead}_max": "fc_tmax",
        }
        missing = [c for c in cols if c not in fc.columns]
        if missing:
            raise KeyError(f"forecast file is missing columns {missing}; found {list(fc.columns)[:8]}...")
        part = fc[["date", *cols]].rename(columns=cols)
        part["lead"] = lead
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def add_features(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    p = t["prior"].clip(0.01, 0.99)
    t["x_prior"] = np.log(p / (1 - p))
    t["x_snow"] = np.log1p(t["fc_snow"].clip(lower=0))
    t["x_any"] = (t["fc_snow"] > 0).astype(float)
    t["x_precip"] = np.log1p(t["fc_precip"].clip(lower=0))
    t["x_tmin"] = t["fc_tmin"]
    t["x_tmax"] = t["fc_tmax"]
    t["x_lead"] = t["lead"].astype(float)
    t["x_any_lead"] = t["x_any"] * t["x_lead"]  # forecast skill fades with lead time
    # Physical interactions: snow (even a trace) needs moisture AND near-freezing air.
    t["x_wetcold"] = ((t["fc_precip"] > 0.1) & (t["fc_tmax"] <= 3)).astype(float)
    t["x_precip_cold"] = t["x_precip"] * np.clip(3 - t["fc_tmax"], 0, 10)
    t["x_marginal"] = ((t["fc_tmin"] <= 0) & (t["fc_tmax"] > 0)).astype(float)  # freeze-thaw day
    return t


def station_table(code: str, labeled: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    clim = climatology(labeled)
    long = long_forecasts(fc).dropna(subset=["fc_snow"])
    long["date"] = pd.to_datetime(long["date"])
    lab = labeled[["date", "snow"]].copy()
    lab["date"] = pd.to_datetime(lab["date"])
    t = long.merge(lab, on="date", how="inner").dropna(subset=["snow"])
    t["station"] = code
    t["season"] = season(t["date"])
    keys = date_key(t["date"])
    t["prior"] = np.nan
    for yr in sorted(t["season"].unique()):
        m = t["season"] == yr
        t.loc[m, "prior"] = keys[m].map(trailing_climatology(labeled, int(yr)))
    t["prior_long"] = keys.map(clim)  # fixed 1991-2020 normals, kept as a second benchmark
    return add_features(t)


def multimodel_long(code: str, df: pd.DataFrame) -> pd.DataFrame:
    """Wide file (date, icon_d1 ... mf_d7) -> one row per (station, date, lead)."""
    parts = []
    for lead in LEADS:
        part = pd.DataFrame({"date": pd.to_datetime(df["date"]), "lead": lead})
        for m in MM_SHORT:
            part[f"snow_{m}"] = df[f"{m}_d{lead}"].to_numpy()
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["station"] = code
    return out


def mm_stats(t: pd.DataFrame) -> pd.DataFrame:
    """Agreement and spread across models. The SAME code builds training and live features.
    The best-match forecast counts as a member; we need at least 3 members, else NaN."""
    t = t.copy()
    cols = [f"snow_{m}" for m in MM_SHORT]
    for c in cols:
        if c not in t.columns:
            t[c] = np.nan
    members = t[cols].copy()
    members["best"] = t["fc_snow"]
    n = members.notna().sum(axis=1)
    t["mm_mean"] = np.log1p(members.mean(axis=1).clip(lower=0))
    t["mm_spread"] = members.std(axis=1)
    t["mm_agree"] = (members > 0).sum(axis=1) / n.replace(0, np.nan)
    t["mm_max"] = np.log1p(members.max(axis=1).clip(lower=0))
    t.loc[n < 3, MM_FEATURES] = np.nan
    return t


def add_multimodel(t: pd.DataFrame, mm_long: pd.DataFrame) -> pd.DataFrame:
    return mm_stats(t.merge(mm_long, on=["station", "date", "lead"], how="left"))


def station_columns(codes: list[str]) -> list[str]:
    return [f"st_{c}" for c in sorted(codes)]


def add_station_dummies(t: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    t = t.copy()
    for c in sorted(codes):
        t[f"st_{c}"] = (t["station"] == c).astype(float)
    return t


def model_features(codes: list[str], multimodel: bool) -> list[str]:
    """Features of the station-effects model (C) or the multi-model model (E)."""
    return [*FEATURES_EXTRA, *station_columns(codes), *(MM_FEATURES if multimodel else [])]


def climatology_table(season_year: int) -> pd.DataFrame:
    """Calendar day x station table of trailing-climatology P(any snow) for the target winter.
    Saved next to the model so the daily job can use it without the raw NOAA files."""
    _, stations = load_config()
    cols = {}
    for st in stations:
        labeled = add_labels(pd.read_csv(RAW / f"ghcn_{st.code}.csv", low_memory=False))
        cols[st.code] = trailing_climatology(labeled, season_year)
    return pd.DataFrame(cols)


def multimodel_available() -> bool:
    _, stations = load_config()
    return all((RAW / f"multimodel_{s.code}.csv").exists() for s in stations)


def build_table(multimodel: bool = False) -> pd.DataFrame:
    _, stations = load_config()
    parts = []
    for s in stations:
        labeled = add_labels(pd.read_csv(RAW / f"ghcn_{s.code}.csv", low_memory=False))
        fc = pd.read_csv(RAW / f"prevruns_{s.code}.csv")
        part = station_table(s.code, labeled, fc)
        if multimodel:
            mm = pd.read_csv(RAW / f"multimodel_{s.code}.csv")
            part = add_multimodel(part, multimodel_long(s.code, mm))
        parts.append(part)
    return pd.concat(parts, ignore_index=True).dropna(subset=[*FEATURES, "snow"])


def main() -> None:
    table = build_table()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_csv(PROCESSED / "training_table.csv", index=False)
    seasons = [int(s) for s in sorted(table["season"].unique())]
    print(f"{len(table):,} rows | {table['station'].nunique()} stations | winters {seasons}")
    summary = (
        table[table["lead"] == 1]
        .groupby("station")
        .agg(days=("snow", "size"), snow_rate=("snow", "mean"),
             prior=("prior", "mean"), fc_any=("x_any", "mean"))
    )
    print(summary.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()

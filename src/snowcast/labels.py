"""Turn NOAA GHCN-Daily snowfall records into Kalshi-style labels.

Kalshi definition: YES if the station records any new snow on the local calendar day,
and a reported trace counts. Snow already on the ground does not count.

GHCN stores a trace as SNOW = 0 with measurement flag "T" (the first field of
SNOW_ATTRIBUTES, e.g. "T,,W,2400"). A missing value is NOT treated as zero, matching
Kalshi's rule that a blank report is not a "no".
"""
import pandas as pd


def measurement_flag(attributes: object) -> str:
    """First comma-separated field of a GHCN attributes string ("M,Q,S,time")."""
    if not isinstance(attributes, str) or not attributes:
        return ""
    return attributes.split(",")[0].strip()


def snow_label(snow: object, attributes: object) -> float:
    """1.0 = snow (incl. trace), 0.0 = no snow, NaN = missing/unusable."""
    m = measurement_flag(attributes)
    q = attributes.split(",")[1].strip() if isinstance(attributes, str) and attributes.count(",") >= 1 else ""
    if q:  # failed a NOAA quality check: don't trust it
        return float("nan")
    if m == "T":
        return 1.0
    if snow is None or pd.isna(snow):
        return float("nan")
    return 1.0 if float(snow) > 0 else 0.0


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Expects columns DATE, SNOW, SNOW_ATTRIBUTES. Adds a 'snow' label column."""
    out = df.copy()
    if "SNOW_ATTRIBUTES" in out:
        attrs = out["SNOW_ATTRIBUTES"]
    else:
        attrs = pd.Series([""] * len(out), index=out.index)
    out["snow"] = [snow_label(s, a) for s, a in zip(out["SNOW"], attrs, strict=True)]
    out["date"] = pd.to_datetime(out["DATE"]).dt.date
    return out[["date", "SNOW", "snow"]]

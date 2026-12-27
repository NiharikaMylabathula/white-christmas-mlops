"""Data layer for the dashboard: loading and shaping only, no Streamlit, so it is unit-testable.

By default the deployed app reads the public repo's CSV files over HTTPS, so it updates itself every time
the daily job commits. Set SNOWCAST_SOURCE=local to read the files on disk instead (for testing).
"""
import json
import os
import re
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(os.getenv("SNOWCAST_ROOT", Path(__file__).resolve().parents[1]))
REMOTE = os.getenv("SNOWCAST_REMOTE",
                   "https://raw.githubusercontent.com/NiharikaMylabathula/white-christmas-mlops/main")
LOCAL_ONLY = os.getenv("SNOWCAST_SOURCE", "remote").lower() == "local"

PREDICTIONS = "data/predictions/predictions.csv"
SHADOW = "data/predictions/shadow_predictions.csv"
KALSHI = "data/raw/kalshi_prices.csv"
OUTCOMES = "data/predictions/outcomes.csv"
SCORECARD_MD = "data/predictions/scorecard.md"

SOURCE_LABELS = {
    "climatology": "Historical base rate",
    "climatology_fallback": "Base rate (feed gap)",
    "model": "Multi-model forecast",
    "fallback": "Backup forecast model",
}


def _read(rel: str, reader):
    """Remote first (so the live site follows the repo), local copy as a fallback."""
    if not LOCAL_ONLY:
        try:
            return reader(f"{REMOTE}/{rel}")
        except Exception:
            pass
    path = ROOT / rel
    return reader(path) if path.exists() else None


def read_csv(rel: str) -> pd.DataFrame | None:
    df = _read(rel, pd.read_csv)
    return None if df is None or df.empty else df


def read_text(rel: str) -> str | None:
    def reader(src):
        if isinstance(src, Path):
            return src.read_text()
        r = requests.get(src, timeout=15)
        r.raise_for_status()
        return r.text
    return _read(rel, reader)


def md_section(md: str | None, heading: str) -> str | None:
    """The body of one '## heading' section of a markdown file, or None."""
    if not md:
        return None
    m = re.search(rf"^## {re.escape(heading)}\s*\n(.*?)(?=^## |\Z)", md, flags=re.S | re.M)
    return m.group(1).strip() if m else None


def read_json(rel: str) -> dict | None:
    def reader(src):
        if isinstance(src, Path):
            return json.loads(src.read_text())
        r = requests.get(src, timeout=15)
        r.raise_for_status()
        return r.json()
    return _read(rel, reader)


def load_stations() -> pd.DataFrame:
    cfg = yaml.safe_load((ROOT / "config" / "stations.yaml").read_text())
    return pd.DataFrame(cfg["stations"]).rename(columns={"code": "station"})[["station", "city", "lat", "lon"]]


def target_date() -> date:
    cfg = yaml.safe_load((ROOT / "config" / "stations.yaml").read_text())
    return date.fromisoformat(cfg["target_date"])


def source_label(source: str) -> str:
    s = str(source)
    key = s.split("_v")[0] if s.startswith(("model_v", "fallback_v")) else s
    return SOURCE_LABELS.get(key, s)


def snow_tier(p: float) -> str:
    """A festive one-liner for how likely snow is. Thresholds are cosmetic, not model output."""
    if pd.isna(p):
        return "🎁 Waiting for a forecast"
    if p >= 0.60:
        return "☃️ Snow globe weather"
    if p >= 0.35:
        return "🌨️ Good odds of flakes"
    if p >= 0.15:
        return "❄️ A flurry is possible"
    return "☀️ Long shot, bring sunglasses"


def countdown(target: date, now: datetime | None = None) -> tuple[int, int]:
    """Days and hours until the start of Dec 25 (US Eastern, close enough for a countdown)."""
    now = now or datetime.now(UTC)
    start = datetime(target.year, target.month, target.day, 5, 0, tzinfo=UTC)  # 00:00 Eastern
    seconds = max(int((start - now).total_seconds()), 0)
    return seconds // 86400, (seconds % 86400) // 3600


def event_start(target: date) -> datetime:
    """00:00 US Eastern on the target day, as UTC (close enough; matches the grading cutoff)."""
    return datetime(target.year, target.month, target.day, 5, 0, tzinfo=UTC)


def event_started(target: date, now: datetime | None = None) -> bool:
    return (now or datetime.now(UTC)) >= event_start(target)


def final_predictions(preds: pd.DataFrame, target: date) -> pd.DataFrame:
    """The last forecast logged before the target day (what gets graded); all rows if none predate it."""
    before = preds[preds["run_date"] < target.isoformat()]
    return latest_predictions(before if len(before) else preds)


def usable_quotes(kalshi: pd.DataFrame | None, target: date | None = None) -> pd.DataFrame | None:
    """Quotes that mean something: still-active markets, and (with a target) only those taken before the
    target day began. A settled market reports bid 0 and ask 1, which averages to a fake 50%."""
    if kalshi is None:
        return None
    k = kalshi.copy()
    if "status" in k.columns:
        k = k[k["status"].astype(str).eq("active")]
    if target is not None:
        k = k[pd.to_datetime(k["fetched_at"], utc=True) < event_start(target)]
    return k


def latest_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    preds = preds.sort_values("run_at_utc")
    return preds.groupby("station", as_index=False).tail(1).reset_index(drop=True)


def latest_market(kalshi: pd.DataFrame | None, target: date | None = None) -> pd.DataFrame:
    kalshi = usable_quotes(kalshi, target)
    if kalshi is None or kalshi.empty:
        return pd.DataFrame(columns=["station", "p_market", "fetched_at"])
    k = kalshi.dropna(subset=["market_prob"]).copy()
    k["fetched_at"] = pd.to_datetime(k["fetched_at"], utc=True)
    last = k.groupby("code")["fetched_at"].transform("max")
    k = k[k["fetched_at"] == last]
    out = k.groupby("code", as_index=False).agg(p_market=("market_prob", "mean"), fetched_at=("fetched_at", "max"))
    return out.rename(columns={"code": "station"})


def compare(latest: pd.DataFrame, market: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    df = stations.merge(latest, on="station", how="left").merge(market, on="station", how="left")
    df = df.rename(columns={"p_snow": "p_model", "climatology": "p_base"})
    df["edge"] = df["p_model"] - df["p_market"]
    df.loc[df["source"].astype(str) == "climatology_fallback", "edge"] = float("nan")  # no forecast, so no edge
    df["label"] = df["source"].map(source_label)
    return df.sort_values("p_model", ascending=False).reset_index(drop=True)


def forecast_mode(latest: pd.DataFrame) -> tuple[str, str]:
    """Headline and detail for what is publishing today."""
    src = latest["source"].astype(str)
    live = src.str.startswith(("model_v", "fallback_v")).sum()
    lead = int(latest["lead"].iloc[0]) if len(latest) else 0
    if live == 0:
        wait = max(lead - 6, 1)
        return "Base rates", f"Forecasts take over in {wait} day{'s' if wait != 1 else ''} (7 days out)"
    return "Live forecasts", f"{live} of {len(latest)} stations use weather models today"


def trend(preds: pd.DataFrame) -> pd.DataFrame:
    p = preds.sort_values("run_at_utc").groupby(["station", "run_date"], as_index=False).tail(1).copy()
    p["run_date"] = pd.to_datetime(p["run_date"])
    p["label"] = p["source"].map(source_label)
    return p.sort_values(["station", "run_date"])


def market_trend(kalshi: pd.DataFrame | None, target: date | None = None) -> pd.DataFrame:
    kalshi = usable_quotes(kalshi, target)
    if kalshi is None or kalshi.empty:
        return pd.DataFrame(columns=["station", "day", "p_market"])
    k = kalshi.dropna(subset=["market_prob"]).copy()
    when = pd.to_datetime(k["fetched_at"], utc=True).dt.tz_convert("America/New_York")
    k["day"] = when.dt.tz_localize(None).dt.normalize()
    out = k.groupby(["code", "day"], as_index=False)["market_prob"].mean()
    return out.rename(columns={"code": "station", "market_prob": "p_market"})


def registry() -> dict:
    return {slot: read_json(f"models/{slot}.json") for slot in ("current", "fallback", "challenger")}


def scorecard(outcomes: pd.DataFrame | None, preds: pd.DataFrame, kalshi: pd.DataFrame | None, target: date):
    """After Dec 25: Brier score of the model's last forecast, the market's last price, and the base rate."""
    if outcomes is None:
        return None
    before = preds[preds["run_date"] < target.isoformat()]
    final = latest_predictions(before)[["station", "p_snow", "climatology"]]
    mk = kalshi.copy() if kalshi is not None else pd.DataFrame(columns=["code", "market_prob", "fetched_at"])
    mk["fetched_at"] = pd.to_datetime(mk["fetched_at"], utc=True)
    mk = mk[mk["fetched_at"] < datetime(target.year, target.month, target.day, 5, 0, tzinfo=UTC)]
    market = latest_market(mk) if len(mk) else pd.DataFrame(columns=["station", "p_market"])
    df = (outcomes.rename(columns={"snowed": "outcome"})[["station", "outcome"]]
          .merge(final, on="station").merge(market[["station", "p_market"]], on="station", how="left"))
    for col, name in (("p_snow", "brier_model"), ("p_market", "brier_market"), ("climatology", "brier_base")):
        df[name] = (df[col] - df["outcome"]) ** 2
    return df

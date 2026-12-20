"""Score today's forecast for the target date and append it to the public prediction log.

The log is append-only: every run adds timestamped rows and nothing is ever edited, so the
git history proves what was predicted, and when.

Lead time = days from today (US Eastern) to the target date. For each station:
- lead 8+        : no forecast skill was measured, so we publish the climatology.
- champion       : the multi-model logistic model (leads 1-6), source "model_vN".
- fallback       : a station-effects logistic model (leads 1-7), source "fallback_vN", used when the
                   champion cannot run (lead 7, or a weather model's forecast is missing).
- last resort    : climatology, source "climatology_fallback". A bad feed never crashes the job.
- shadow         : a challenger model is scored too, but only written to the shadow log.
"""
import json
import sys
import time
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from snowcast.config import MODELS, PREDICTIONS, load_config
from snowcast.features import MM_FEATURES, MM_SHORT, add_features, add_station_dummies, mm_stats
from snowcast.ingest.multimodel import fetch_live
from snowcast.ingest.openmeteo import fetch_forecast

LOG = PREDICTIONS / "predictions.csv"
SHADOW_LOG = PREDICTIONS / "shadow_predictions.csv"
MIN_LEAD, MAX_LEAD = 1, 7


def load_slot(registry, slot: str):
    path = registry / f"{slot}.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    return joblib.load(registry / meta["file"]), meta


def load_registry(registry=MODELS):
    """Backward-compatible: the champion model, its metadata, and the climatology table."""
    model, meta = load_slot(registry, "current")
    return model, meta, pd.read_csv(registry / "climatology.csv", index_col="mmdd")


def build_row(code: str, codes: list[str], prior: float, lead: int, fc: dict,
              mm: dict | None) -> pd.DataFrame:
    row = {"station": code, "prior": prior, "lead": max(lead, MIN_LEAD),
           "fc_snow": fc["snowfall_sum"], "fc_precip": fc["precipitation_sum"],
           "fc_tmin": fc["temperature_2m_min"], "fc_tmax": fc["temperature_2m_max"]}
    for m in MM_SHORT:
        row[f"snow_{m}"] = (mm or {}).get(f"snow_{m}", float("nan"))
    return mm_stats(add_station_dummies(add_features(pd.DataFrame([row])), codes))


def score(model, meta: dict, row: pd.DataFrame, lead: int) -> float | None:
    """Probability, or None if this model cannot run (lead too long, or an input is missing)."""
    if lead > meta.get("max_lead", MAX_LEAD):
        return None
    missing = [f for f in meta["features"] if f not in row.columns]
    x = row.reindex(columns=meta["features"])
    if missing or x.isna().any().any():
        return None
    return float(model.predict_proba(x)[:, 1][0])


def score_station(model, meta, prior: float, lead: int, fc: dict | None) -> tuple[float, str]:
    """Single-model scoring (kept for simple callers and tests)."""
    if fc is None or lead > MAX_LEAD:
        return prior, "climatology"
    p = score(model, meta, build_row("", [], prior, lead, fc, None), lead)
    if p is None:
        return prior, "climatology_fallback"
    return p, f"model_v{meta['version']}"


ATTEMPTS = 3      # a feed that fails is tried again before the station falls back to the base rate
RETRY_WAIT = 20   # seconds, times the attempt number


def _safe(fn, *args, what: str):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fn(*args)
        except Exception as e:  # a feed outage must degrade the forecast, not stop the daily record
            print(f"WARNING: {what} failed, attempt {attempt}/{ATTEMPTS} ({type(e).__name__}: {e})")
            if attempt < ATTEMPTS:
                time.sleep(RETRY_WAIT * attempt)
    return None


def _day(df: pd.DataFrame | None, target: date) -> dict | None:
    if df is None or df.empty:
        return None
    match = df[df["date"] == target]
    return match.iloc[0].to_dict() if len(match) else None


def run(today: date | None = None, registry=MODELS, fetch=fetch_forecast, fetch_mm=fetch_live,
        log=LOG, shadow_log=None) -> pd.DataFrame:
    target_str, stations = load_config()
    target = date.fromisoformat(target_str)
    run_at = datetime.now(UTC)
    today = today or run_at.astimezone(ZoneInfo("America/New_York")).date()
    lead = (target - today).days
    if lead < 0:
        sys.exit(f"Target date {target} has already passed.")
    shadow_log = shadow_log if shadow_log is not None else (log.parent / "shadow_predictions.csv")

    champion = load_slot(registry, "current")
    fallback = load_slot(registry, "fallback")
    challenger = load_slot(registry, "challenger")
    clim = pd.read_csv(registry / "climatology.csv", index_col="mmdd")
    models = [m for m in (champion, fallback, challenger) if m]
    needs_mm = any(MM_FEATURES[0] in meta["features"] for _, meta in models)
    codes = sorted(s.code for s in stations)
    key = target.month * 100 + target.day

    def record(s, prior, p, source, meta):
        return {"run_at_utc": run_at.isoformat(timespec="seconds"), "run_date": today.isoformat(),
                "target_date": target.isoformat(), "station": s.code, "lead": lead,
                "source": source, "p_snow": round(p, 4), "climatology": round(prior, 4),
                "model_version": meta["version"] if meta else ""}

    rows, shadow_rows = [], []
    for s in stations:
        prior = float(clim.loc[key, s.code])
        fc = mm = None
        if lead <= MAX_LEAD:
            fc = _day(_safe(fetch, s.lat, s.lon, s.tz, what=f"{s.code} forecast"), target)
            if fc is not None and needs_mm:
                mm = _day(_safe(fetch_mm, s.lat, s.lon, s.tz, what=f"{s.code} multi-model forecast"), target)
        if fc is None:
            source = "climatology" if lead > MAX_LEAD else "climatology_fallback"
            rows.append(record(s, prior, prior, source, None))
            continue
        row = build_row(s.code, codes, prior, lead, fc, mm)
        chosen = None
        for tag, slot in (("model", champion), ("fallback", fallback)):
            if slot and (p := score(*slot, row, lead)) is not None:
                chosen = (p, f"{tag}_v{slot[1]['version']}", slot[1])
                break
        if chosen:
            rows.append(record(s, prior, *chosen))
        else:
            rows.append(record(s, prior, prior, "climatology_fallback", None))
        if challenger and (p := score(*challenger, row, lead)) is not None:
            shadow_rows.append(record(s, prior, p, f"challenger_v{challenger[1]['version']}", challenger[1]))

    log.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(log, mode="a", header=not log.exists(), index=False)
    if shadow_rows:
        pd.DataFrame(shadow_rows).to_csv(shadow_log, mode="a", header=not shadow_log.exists(), index=False)
    return out


def main() -> None:
    out = run()
    print(out[["station", "lead", "source", "p_snow", "climatology"]].to_string(index=False))


if __name__ == "__main__":
    main()

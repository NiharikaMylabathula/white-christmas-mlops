"""Lock the final forecasts the evening before the target day.

The graded forecast for each station is the last one logged before the target day (see grade.py). This
script freezes exactly that selection, together with the last Kalshi price, into
data/predictions/final_forecast.csv, and writes data/predictions/LOCK.md with the time and the file's
SHA-256. The lock workflow then commits both and tags the commit, so the git history shows the forecasts
existed before Dec 25. It refuses to overwrite an existing lock.

Check it yourself:  shasum -a 256 data/predictions/final_forecast.csv   (compare with LOCK.md)
"""
import hashlib
import sys
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from snowcast.config import PREDICTIONS, RAW, load_config
from snowcast.grade import _last_market

FINAL = PREDICTIONS / "final_forecast.csv"
NOTE = PREDICTIONS / "LOCK.md"
COLUMNS = ["station", "run_at_utc", "run_date", "lead", "source", "model_version", "p_snow", "climatology",
           "p_market"]


def build_lock(preds: pd.DataFrame, kalshi: pd.DataFrame | None, target: date) -> pd.DataFrame:
    before = preds[preds["run_date"] < target.isoformat()].sort_values("run_at_utc")
    final = before.groupby("station", as_index=False).tail(1)
    out = final.merge(_last_market(kalshi, target), on="station", how="left")
    return out[COLUMNS].sort_values("station").reset_index(drop=True)


def problems(lock: pd.DataFrame, codes: list[str], target: date) -> list[str]:
    """Things worth knowing before the forecast is frozen. None of them blocks the lock."""
    out = [f"{c}: no forecast logged" for c in sorted(set(codes) - set(lock["station"]))]
    day_before = (target - timedelta(days=1)).isoformat()
    for r in lock.itertuples():
        if str(r.source).startswith("climatology"):
            out.append(f"{r.station}: the final row is a base rate ({r.source}), not a weather forecast")
        elif str(r.source).startswith("fallback"):
            out.append(f"{r.station}: used the backup model ({r.source})")
        if r.run_date != day_before:
            out.append(f"{r.station}: last forecast is from {r.run_date}, not {day_before}")
        if pd.isna(r.p_market):
            out.append(f"{r.station}: no Kalshi price before the day began")
    return out


def main(today: date | None = None, force: bool = False) -> int:
    target_s, stations = load_config()
    target = date.fromisoformat(target_s)
    today = today or datetime.now(ZoneInfo("America/New_York")).date()
    if FINAL.exists() and not force:
        print(f"Already locked ({FINAL.name} exists). Nothing changed.")
        return 0
    if today != target - timedelta(days=1) and not force:
        print(f"Too early or too late: the lock runs on {target - timedelta(days=1)} (today is {today}).")
        return 1
    preds = pd.read_csv(PREDICTIONS / "predictions.csv")
    kalshi_path = RAW / "kalshi_prices.csv"
    kalshi = pd.read_csv(kalshi_path) if kalshi_path.exists() else None
    lock = build_lock(preds, kalshi, target)
    if lock.empty:
        print("No forecasts to lock.")
        return 1
    lock.to_csv(FINAL, index=False)
    digest = hashlib.sha256(FINAL.read_bytes()).hexdigest()
    notes = problems(lock, [s.code for s in stations], target)
    NOTE.write_text("\n".join([
        f"# Final forecasts locked for {target:%b %d, %Y}", "",
        f"Locked at {datetime.now(UTC).isoformat(timespec='seconds')} (UTC).", "",
        f"- File: `data/predictions/{FINAL.name}` ({len(lock)} stations)",
        f"- SHA-256: `{digest}`",
        "- Check: `shasum -a 256 data/predictions/final_forecast.csv`", "",
        "The graded forecast for each station is its last forecast before the day began, and the market "
        "price is the last Kalshi price before the day began. Nothing is published after this.", "",
        "## Things worth knowing" if notes else "## No issues found", "",
        *[f"- {n}" for n in notes], ""]))
    print(lock.to_string(index=False))
    print(f"SHA-256 {digest}")
    for n in notes:
        print(f"NOTE: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main(force="--force" in sys.argv))

"""Sanity checks on the data files the daily job writes. Plain pandas, no extra library.

An ERROR means a file is wrong (a probability outside 0-1, a missing station). A WARNING means a number
looks odd but is possible. The daily workflow runs this after scoring; a failure is visible in the run
but never stops the forecast from being committed.
"""
import sys

import pandas as pd

from snowcast.config import PREDICTIONS, RAW, load_config

PRED_COLS = ["run_at_utc", "run_date", "target_date", "station", "lead", "source", "p_snow", "climatology"]
SOURCES = ("climatology", "climatology_fallback", "model_v", "fallback_v")


def check_predictions(df: pd.DataFrame, codes: list[str]) -> list[tuple[str, str]]:
    out = []
    missing = [c for c in PRED_COLS if c not in df.columns]
    if missing:
        return [("ERROR", f"predictions.csv is missing columns {missing}")]
    for col in ("p_snow", "climatology"):
        bad = df[~df[col].between(0, 1)]
        if len(bad):
            out.append(("ERROR", f"{len(bad)} rows have {col} outside 0-1 or empty"))
    unknown = sorted(set(df["station"]) - set(codes))
    if unknown:
        out.append(("ERROR", f"unknown stations {unknown}"))
    odd = df[~df["source"].astype(str).str.startswith(SOURCES)]
    if len(odd):
        out.append(("ERROR", f"unexpected source labels {sorted(set(odd['source']))}"))
    if df.duplicated(["run_at_utc", "station", "target_date"]).any():
        out.append(("ERROR", "the same station was logged twice in one run"))
    last = df[df["run_at_utc"] == df["run_at_utc"].max()]
    lacking = sorted(set(codes) - set(last["station"]))
    if lacking:
        out.append(("ERROR", f"the latest run is missing {lacking}"))
    base = last[last["source"] == "climatology_fallback"]["station"].tolist()
    if base:
        out.append(("WARNING", f"latest run used the base rate because a feed failed for {base}"))
    return out


def check_kalshi(df: pd.DataFrame, codes: list[str]) -> list[tuple[str, str]]:
    out = []
    bad = df[df["market_prob"].notna() & ~df["market_prob"].between(0, 1)]
    if len(bad):
        out.append(("ERROR", f"{len(bad)} Kalshi prices outside 0-1"))
    crossed = df[df["yes_bid"].notna() & df["yes_ask"].notna() & (df["yes_bid"] > df["yes_ask"])]
    if len(crossed):
        out.append(("WARNING", f"{len(crossed)} Kalshi quotes have the bid above the ask"))
    last = df[df["fetched_at"] == df["fetched_at"].max()]
    lacking = sorted(set(codes) - set(last["code"]))
    if lacking:
        out.append(("WARNING", f"the latest Kalshi snapshot has no price for {lacking}"))
    return out


def main() -> int:
    _, stations = load_config()
    codes = [s.code for s in stations]
    problems = []
    if (PREDICTIONS / "predictions.csv").exists():
        problems += check_predictions(pd.read_csv(PREDICTIONS / "predictions.csv"), codes)
    if (RAW / "kalshi_prices.csv").exists():
        problems += check_kalshi(pd.read_csv(RAW / "kalshi_prices.csv"), codes)
    for level, msg in problems:
        print(f"{level}: {msg}")
    if not problems:
        print("All checks passed.")
    return 1 if any(level == "ERROR" for level, _ in problems) else 0


if __name__ == "__main__":
    sys.exit(main())

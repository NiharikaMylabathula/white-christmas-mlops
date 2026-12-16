"""Grade the Dec 25 forecasts against what NOAA recorded, then write the public scorecard.

Run it from Dec 26: NOAA's value for a day often arrives a day or two late, so a station whose
number is not out yet stays "pending" and the next run picks it up. A blank report is never turned
into "no snow" (Kalshi's rule too).

Outputs, both committed to the repo:
- data/predictions/outcomes.csv  : station, snowed (0/1) ... the dashboard scoreboard reads this
- data/predictions/scorecard.md  : Brier scores of the model, the Kalshi market and the base rate

Kalshi settles on the National Weather Service report, which can differ from GHCN in rare cases.
To grade a station the way Kalshi settled it, put a row (station,snowed) in
data/predictions/outcomes_manual.csv; manual rows win over NOAA.
"""
import sys
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from snowcast.config import PREDICTIONS, RAW, load_config
from snowcast.ingest.ghcn import fetch_station
from snowcast.labels import add_labels

OUTCOMES = PREDICTIONS / "outcomes.csv"
MANUAL = PREDICTIONS / "outcomes_manual.csv"
SCORECARD = PREDICTIONS / "scorecard.md"
COLUMNS = ["station", "target_date", "snowed", "source", "snow_raw", "graded_at_utc"]


def label_for(df: pd.DataFrame, target: date) -> tuple[int, float] | None:
    """(snowed, raw SNOW value) for the target day, or None if NOAA has no usable value yet."""
    lab = add_labels(df)
    row = lab[lab["date"] == target]
    if row.empty or pd.isna(row["snow"].iloc[0]):
        return None
    return int(row["snow"].iloc[0]), row["SNOW"].iloc[0]


def grade(stations, target: date, fetch=fetch_station, existing: pd.DataFrame | None = None,
          manual: pd.DataFrame | None = None, now: datetime | None = None) -> pd.DataFrame:
    """Outcomes for every station that can be graded. Already-graded stations are kept as they are."""
    now = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    rows = {} if existing is None else {r["station"]: r for r in existing.to_dict("records")}
    start = (target - timedelta(days=7)).isoformat()
    for s in stations:
        if s.code in rows:
            continue
        try:
            res = label_for(fetch(s.ghcn_id, start), target)
        except Exception as e:  # a NOAA outage must not crash the run: the station stays pending
            print(f"{s.code}: NOAA fetch failed ({type(e).__name__}), pending")
            continue
        if res is None:
            print(f"{s.code}: NOAA has no value for {target} yet, pending")
            continue
        rows[s.code] = dict(station=s.code, target_date=target.isoformat(), snowed=res[0],
                            source="noaa_ghcn", snow_raw=res[1], graded_at_utc=now)
    if manual is not None:
        for r in manual.to_dict("records"):
            rows[r["station"]] = dict(station=r["station"], target_date=target.isoformat(),
                                      snowed=int(r["snowed"]), source="manual", snow_raw=float("nan"),
                                      graded_at_utc=now)
    out = pd.DataFrame(list(rows.values()), columns=COLUMNS)
    return out.sort_values("station").reset_index(drop=True)


def _last_market(kalshi: pd.DataFrame | None, target: date) -> pd.DataFrame:
    """Last Kalshi snapshot taken before the target day began (midnight US Eastern)."""
    if kalshi is None or kalshi.empty:
        return pd.DataFrame(columns=["station", "p_market"])
    k = kalshi.dropna(subset=["market_prob"]).copy()
    k["fetched_at"] = pd.to_datetime(k["fetched_at"], utc=True)
    k = k[k["fetched_at"] < datetime(target.year, target.month, target.day, 5, 0, tzinfo=UTC)]
    if k.empty:
        return pd.DataFrame(columns=["station", "p_market"])
    k = k[k["fetched_at"] == k.groupby("code")["fetched_at"].transform("max")]
    out = k.groupby("code", as_index=False)["market_prob"].mean()
    return out.rename(columns={"code": "station", "market_prob": "p_market"})


def final_table(outcomes: pd.DataFrame, preds: pd.DataFrame, kalshi: pd.DataFrame | None,
                target: date) -> pd.DataFrame:
    """One row per graded station: the last forecast before Dec 25 and the last market price."""
    before = preds[preds["run_date"] < target.isoformat()].sort_values("run_at_utc")
    final = before.groupby("station", as_index=False).tail(1)[["station", "p_snow", "climatology"]]
    df = (outcomes[["station", "snowed"]].rename(columns={"snowed": "outcome"})
          .merge(final, on="station").merge(_last_market(kalshi, target), on="station", how="left"))
    for col, name in (("p_snow", "brier_model"), ("p_market", "brier_market"), ("climatology", "brier_base")):
        df[name] = (df[col] - df["outcome"]) ** 2
    return df


def by_lead(outcomes: pd.DataFrame, preds: pd.DataFrame, kalshi: pd.DataFrame | None,
            target: date) -> pd.DataFrame:
    """Mean Brier score by days-ahead, on the days where both the model and the market were logged."""
    if kalshi is None or kalshi.empty:
        return pd.DataFrame()
    p = preds[preds["run_date"] < target.isoformat()].sort_values("run_at_utc")
    p = p.groupby(["station", "run_date"], as_index=False).tail(1)
    k = kalshi.dropna(subset=["market_prob"]).copy()
    k["run_date"] = pd.to_datetime(k["fetched_at"], utc=True).dt.strftime("%Y-%m-%d")
    k = k.groupby(["code", "run_date"], as_index=False)["market_prob"].mean()
    k = k.rename(columns={"code": "station", "market_prob": "p_market"})
    d = (p.merge(outcomes[["station", "snowed"]], on="station").merge(k, on=["station", "run_date"]))
    d = d[d["lead"] >= 1]
    if d.empty:
        return pd.DataFrame()
    for col, name in (("p_snow", "model"), ("p_market", "market"), ("climatology", "base")):
        d[name] = (d[col] - d["snowed"]) ** 2
    out = d.groupby("lead").agg(n=("station", "size"), model=("model", "mean"),
                                market=("market", "mean"), base=("base", "mean"))
    return out.reset_index().sort_values("lead", ascending=False)


def _md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    body = ("| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False))
    return head + "\n".join(body)


def _pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:.0%}"


def _b(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:.3f}"


def render(outcomes: pd.DataFrame, preds: pd.DataFrame, kalshi: pd.DataFrame | None, target: date,
           n_stations: int) -> str:
    t = final_table(outcomes, preds, kalshi, target)
    lines = [f"# Snowcast scorecard: snow on {target:%b %d, %Y}", "",
             f"Graded {len(outcomes)} of {n_stations} stations"
             + ("" if len(outcomes) == n_stations else " (partial: NOAA has not reported the rest yet)")
             + ". Lower Brier score is better. The model's last forecast and the Kalshi market's last price "
               "are both from before the day began.", ""]
    if t.empty:
        return "\n".join(lines + ["No graded station has a matching forecast yet.", ""])
    shown = pd.DataFrame({
        "station": t["station"], "snowed": t["outcome"].map({1: "yes", 0: "no"}),
        "model": t["p_snow"].map(_pct), "market": t["p_market"].map(_pct),
        "base rate": t["climatology"].map(_pct),
        "Brier model": t["brier_model"].map(_b), "Brier market": t["brier_market"].map(_b),
        "Brier base": t["brier_base"].map(_b)})
    lines += [_md(shown), "",
              f"**Mean Brier:** model {_b(t['brier_model'].mean())}, market {_b(t['brier_market'].mean())}, "
              f"base rate {_b(t['brier_base'].mean())}", ""]
    lead = by_lead(outcomes, preds, kalshi, target)
    if not lead.empty:
        lead = lead.assign(**{c: lead[c].map(_b) for c in ("model", "market", "base")})
        lines += ["## By days ahead", "",
                  "Mean Brier on days where both the model and the market were logged (`n` = station-days).",
                  "", _md(lead.rename(columns={"lead": "days ahead"})), ""]
    lines += ["_Caveat: this is one weather outcome per city, so a few cities decide the result. Forecasts "
              "for the same night are strongly related, so the by-days-ahead rows are not independent "
              "tests. The model, the market and the base rate are scored on identical stations._", ""]
    return "\n".join(lines)


def main(today: date | None = None) -> int:
    target_s, stations = load_config()
    target = date.fromisoformat(target_s)
    today = today or datetime.now(UTC).date()
    if today <= target:
        print(f"Too early: {target} has not finished yet (today is {today}).")
        return 0
    existing = pd.read_csv(OUTCOMES) if OUTCOMES.exists() else None
    manual = pd.read_csv(MANUAL) if MANUAL.exists() else None
    if existing is not None and len(existing) >= len(stations) and manual is None:
        print("All stations are already graded.")
        return 0
    outcomes = grade(stations, target, existing=existing, manual=manual)
    if outcomes.empty:
        print("Nothing could be graded yet. Try again tomorrow.")
        return 0
    outcomes.to_csv(OUTCOMES, index=False)
    preds = pd.read_csv(PREDICTIONS / "predictions.csv")
    kalshi_path = RAW / "kalshi_prices.csv"
    kalshi = pd.read_csv(kalshi_path) if kalshi_path.exists() else None
    SCORECARD.write_text(render(outcomes, preds, kalshi, target, len(stations)))
    print(f"Graded {len(outcomes)}/{len(stations)} stations -> {OUTCOMES.name}, {SCORECARD.name}")
    print(outcomes[["station", "snowed", "source"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

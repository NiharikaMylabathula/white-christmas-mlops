"""Grade the daily "tomorrow" forecasts against NOAA and keep a running scorecard.

Every daily run also forecasts the NEXT day (lead 1) from the same download (see predict.py). Each of
those is graded the following days, so by Dec 25 there are about four extra graded forecasts per
station. They test the model against the base rate; Kalshi only lists Dec 25, so there is no market
comparison here.

Outputs, both committed:
- data/predictions/nextday_outcomes.csv   : what NOAA recorded for each forecast day
- data/predictions/nextday_scorecard.md   : running Brier scores of the model vs the base rate
"""
import sys
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from snowcast.config import PREDICTIONS, load_config
from snowcast.grade import label_for
from snowcast.ingest.ghcn import fetch_station

PREDICTIONS_FILE = PREDICTIONS / "nextday_predictions.csv"
OUTCOMES = PREDICTIONS / "nextday_outcomes.csv"
SCORECARD = PREDICTIONS / "nextday_scorecard.md"
COLUMNS = ["station", "target_date", "snowed", "source", "graded_at_utc"]


def latest_forecasts(preds: pd.DataFrame) -> pd.DataFrame:
    """One forecast per station and target day: the last one logged."""
    return (preds.sort_values("run_at_utc").groupby(["station", "target_date"], as_index=False).tail(1)
            .reset_index(drop=True))


def grade_nextday(preds: pd.DataFrame, stations, today: date, fetch=fetch_station,
                  existing: pd.DataFrame | None = None, now: datetime | None = None) -> pd.DataFrame:
    """Outcomes for every forecast whose day has finished and NOAA has reported. Graded rows are kept."""
    now_s = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    done = set() if existing is None else set(zip(existing["station"], existing["target_date"], strict=True))
    rows = [] if existing is None else existing.to_dict("records")
    f = latest_forecasts(preds)
    f = f[f["target_date"] < today.isoformat()]
    ids = {s.code: s.ghcn_id for s in stations}
    for code, grp in f.groupby("station"):
        todo = [d for d in grp["target_date"] if (code, d) not in done]
        if not todo or code not in ids:
            continue
        start = (date.fromisoformat(min(todo)) - timedelta(days=3)).isoformat()
        try:
            noaa = fetch(ids[code], start)
        except Exception as e:  # a NOAA outage must not crash the run: these stay pending
            print(f"{code}: NOAA fetch failed ({type(e).__name__}), pending")
            continue
        for d in todo:
            res = label_for(noaa, date.fromisoformat(d))
            if res is not None:
                rows.append(dict(station=code, target_date=d, snowed=res[0], source="noaa_ghcn",
                                 graded_at_utc=now_s))
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(["target_date", "station"]).reset_index(drop=True)


def scored(preds: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    d = latest_forecasts(preds).merge(outcomes[["station", "target_date", "snowed"]],
                                      on=["station", "target_date"])
    d["brier_model"] = (d["p_snow"] - d["snowed"]) ** 2
    d["brier_base"] = (d["climatology"] - d["snowed"]) ** 2
    return d


def _skill(model: float, base: float) -> float:
    return float("nan") if base == 0 else 1 - model / base


def render(preds: pd.DataFrame, outcomes: pd.DataFrame) -> str:
    d = scored(preds, outcomes)
    lines = ["# Snowcast: next-day forecasts, running scorecard", "",
             "Each day the model also forecasts tomorrow, and the result is graded against NOAA the "
             "following days. Skill is 1 - Brier(model) / Brier(base rate); above 0 beats the base rate. "
             "Kalshi only lists Dec 25, so there is no market comparison here.", ""]
    if d.empty:
        return "\n".join(lines + ["Nothing is graded yet.", ""])
    by_day = d.groupby("target_date").agg(stations=("station", "size"), model=("brier_model", "mean"),
                                          base=("brier_base", "mean")).reset_index()
    by_day["skill"] = [_skill(m, b) for m, b in zip(by_day["model"], by_day["base"], strict=True)]
    shown = by_day.assign(model=by_day["model"].map("{:.3f}".format),
                          base=by_day["base"].map("{:.3f}".format),
                          skill=by_day["skill"].map("{:+.2f}".format))
    head = "| " + " | ".join(["day", "stations", "Brier model", "Brier base rate", "skill"]) + " |\n"
    head += "|---|---|---|---|---|\n"
    body = "\n".join(f"| {r.target_date} | {r.stations} | {r.model} | {r.base} | {r.skill} |"
                     for r in shown.itertuples())
    m, b = d["brier_model"].mean(), d["brier_base"].mean()
    lines += [head + body, "",
              f"**Overall:** {len(d)} graded forecasts over {len(by_day)} days. Brier model {m:.3f}, "
              f"base rate {b:.3f}, skill {_skill(m, b):+.2f}.", "",
              "_A handful of days is a very small sample, and every station on the same day shares the "
              "same weather, so treat this as a sanity check, not proof._", ""]
    return "\n".join(lines)


def main(today: date | None = None) -> int:
    if not PREDICTIONS_FILE.exists():
        print("No next-day forecasts logged yet.")
        return 0
    _, stations = load_config()
    today = today or datetime.now(UTC).date()
    preds = pd.read_csv(PREDICTIONS_FILE)
    existing = pd.read_csv(OUTCOMES) if OUTCOMES.exists() else None
    outcomes = grade_nextday(preds, stations, today, existing=existing)
    if outcomes.empty:
        print("Nothing could be graded yet.")
        return 0
    outcomes.to_csv(OUTCOMES, index=False)
    SCORECARD.write_text(render(preds, outcomes))
    print(f"Graded {len(outcomes)} next-day forecasts -> {OUTCOMES.name}, {SCORECARD.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

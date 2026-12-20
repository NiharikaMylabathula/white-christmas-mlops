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

import numpy as np
import pandas as pd

from snowcast.config import PREDICTIONS, RAW, load_config
from snowcast.ingest.ghcn import fetch_station
from snowcast.labels import add_labels

OUTCOMES = PREDICTIONS / "outcomes.csv"
MANUAL = PREDICTIONS / "outcomes_manual.csv"
SCORECARD = PREDICTIONS / "scorecard.md"
COLUMNS = ["station", "target_date", "snowed", "source", "snow_raw", "graded_at_utc"]

# Fixed in advance in docs/GRADING_PLAN.md. Do not change these after Dec 20.
BOOT_N, BOOT_SEED, BOOT_LEVEL = 10_000, 2026, 0.95  # win rule: 95% range of (model - market) Brier
MIN_STATIONS = 6                                   # fewer stations than this: no verdict
EDGE_MIN, FEE_RATE = 0.05, 0.07                    # paper trades: model and market differ by 5+ points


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


def paired_bootstrap(diff, n: int = BOOT_N, seed: int = BOOT_SEED, level: float = BOOT_LEVEL):
    """(mean, low, high, n_stations) of a per-station difference, resampling stations with replacement.
    The difference is Brier(model) - Brier(other): negative means the model did better."""
    d = np.asarray(pd.Series(diff).dropna(), dtype=float)
    if len(d) < MIN_STATIONS:
        return None
    means = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi), len(d)


def verdict(res) -> str:
    """The pre-registered rule: BETTER only if the WHOLE range is below zero."""
    if res is None:
        return f"no verdict (fewer than {MIN_STATIONS} stations)"
    _, lo, hi, _ = res
    if hi < 0:
        return "BETTER (the whole range is below zero)"
    if lo > 0:
        return "WORSE (the whole range is above zero)"
    return "within noise (the range includes zero)"


def _last_quotes(kalshi: pd.DataFrame | None, target: date) -> pd.DataFrame:
    """Last bid and ask per station before the target day began (for the hypothetical trades)."""
    cols = ["station", "bid", "ask"]
    if kalshi is None or kalshi.empty or not {"yes_bid", "yes_ask"} <= set(kalshi.columns):
        return pd.DataFrame(columns=cols)
    k = kalshi.dropna(subset=["market_prob"]).copy()
    k["fetched_at"] = pd.to_datetime(k["fetched_at"], utc=True)
    k = k[k["fetched_at"] < datetime(target.year, target.month, target.day, 5, 0, tzinfo=UTC)]
    if k.empty:
        return pd.DataFrame(columns=cols)
    k = k[k["fetched_at"] == k.groupby("code")["fetched_at"].transform("max")]
    out = k.groupby("code", as_index=False).agg(bid=("yes_bid", "mean"), ask=("yes_ask", "mean"))
    return out.rename(columns={"code": "station"})


def paper_trades(t: pd.DataFrame, quotes: pd.DataFrame, edge_min: float = EDGE_MIN,
                 fee_rate: float = FEE_RATE) -> pd.DataFrame:
    """HYPOTHETICAL trades, no real money. One contract per station where the model and the market
    differ by at least `edge_min`: buy YES at the ask if the model is higher, buy NO (1 - bid) if lower.
    The fee is an approximation (fee_rate x price x (1 - price)), not Kalshi's exact schedule."""
    cols = ["station", "side", "price", "edge", "snowed", "fee", "profit"]
    d = t.merge(quotes, on="station", how="left")
    rows = []
    for r in d.itertuples():
        if pd.isna(r.p_market) or pd.isna(r.bid) or pd.isna(r.ask):
            continue
        edge = r.p_snow - r.p_market
        if abs(edge) < edge_min:
            continue
        side, price, win = ("YES", r.ask, r.outcome == 1) if edge > 0 else ("NO", 1 - r.bid, r.outcome == 0)
        fee = fee_rate * price * (1 - price)
        rows.append(dict(station=r.station, side=side, price=price, edge=edge, snowed=int(r.outcome),
                         fee=fee, profit=(1.0 if win else 0.0) - price - fee))
    return pd.DataFrame(rows, columns=cols)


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


def _sb(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:+.3f}"


def _verdict_section(t: pd.DataFrame) -> list[str]:
    rows = []
    for name, other in (("model - market", "brier_market"), ("model - base rate", "brier_base")):
        res = paired_bootstrap(t["brier_model"] - t[other])
        rng = "n/a" if res is None else f"[{_sb(res[1])}, {_sb(res[2])}]"
        rows.append({"comparison": name, "mean difference": "n/a" if res is None else _sb(res[0]),
                     f"{BOOT_LEVEL:.0%} range": rng, "stations": "n/a" if res is None else res[3],
                     "verdict": verdict(res)})
    return ["## Did the model win?", "",
            f"The rule was fixed in advance (docs/GRADING_PLAN.md): resample the stations {BOOT_N:,} "
            f"times and take the {BOOT_LEVEL:.0%} range of the average Brier difference. Negative means "
            "the model did better. It counts as better only if the whole range is below zero.", "",
            _md(pd.DataFrame(rows)), "",
            "_Stations that share a weather system are not independent, so the real uncertainty is larger "
            "than this range shows._", ""]


def _paper_section(t: pd.DataFrame, kalshi: pd.DataFrame | None, target: date) -> list[str]:
    trades = paper_trades(t, _last_quotes(kalshi, target))
    head = ["## Hypothetical paper trades", "",
            f"No real money. One contract per station where the model and the market differed by at least "
            f"{EDGE_MIN * 100:.0f} points, bought at the quoted price plus an approximate fee. Profit is per "
            "contract in dollars.", ""]
    if trades.empty:
        return head + ["No station qualified for a trade.", ""]
    shown = trades.assign(price=trades["price"].map(_b), edge=trades["edge"].map(_sb),
                          fee=trades["fee"].map(_b), profit=trades["profit"].map(_sb),
                          snowed=trades["snowed"].map({1: "yes", 0: "no"}))
    return head + [_md(shown), "",
                   f"**Total: {trades['profit'].sum():+.2f} dollars on {len(trades)} contracts.** "
                   "Trades that share a weather system win or lose together, so this is not evidence of a "
                   "profitable strategy.", ""]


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
    lines += _verdict_section(t) + _paper_section(t, kalshi, target)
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

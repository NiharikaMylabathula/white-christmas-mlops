# Grading plan: written before Dec 25

Written on Dec 20, 2026, before any Dec 25 result exists. The commit time in git is the proof. This file
is not edited after it is committed. If something has to change, the change goes in a new file that says
what changed and why, and the scorecard says so too.

## The question

Will the model's snow forecasts for Dec 25, 2026 score better than the Kalshi market's prices?

## What is being graded

- **The event.** Any new snow recorded at the station on the local calendar day of Dec 25, 2026. A trace
  counts. A blank report is never counted as "no snow". Snow already on the ground does not count.
- **The stations.** The 11 Kalshi settlement stations in `config/stations.yaml`.
- **The model's forecast.** For each station, the last forecast logged before Dec 25 began. A final run is
  made on Dec 24 at about 5pm ET and frozen in `data/predictions/final_forecast.csv`, with its SHA-256 in
  `data/predictions/LOCK.md` and the git tag `final-forecast-2026-12-24`. Nothing is published on Dec 25.
- **The market's price.** The last Kalshi price (middle of the bid and ask) taken before 00:00 ET on Dec 25.
- **The base rate.** The trailing 15-winter share of Dec 25s with snow at that station, as logged with each
  forecast.
- **The outcome.** NOAA GHCN-Daily. If Kalshi settles a station differently (it uses National Weather
  Service reports), the settled result is put in `data/predictions/outcomes_manual.csv` and used instead.
  Any such override is listed on the scorecard.

## The score

The Brier score: the average of (forecast probability - outcome)^2 over the stations, where the outcome is
1 for snow and 0 for none. Lower is better.

## The win rule

1. For each station, compute Brier(model) - Brier(market).
2. Resample the stations with replacement 10,000 times (seed 2026), take the average each time, and use the
   2.5th to 97.5th percentile range of those averages.
3. **The model counts as better than the market only if the whole range is below zero.** If the whole range
   is above zero, it counts as worse. If the range includes zero, the result is "within noise", and that is
   what will be reported.
4. With fewer than 6 stations graded and priced, no verdict is given.

The same test is run against the base rate. The code is `paired_bootstrap` and `verdict` in
`src/snowcast/grade.py`. The constants in it are fixed.

## What I expect, and what this cannot show

- Eleven stations on one day is a very small sample, and stations that share a weather system are not
  independent. The honest range is wider than the bootstrap shows. "Within noise" is the most likely
  result, and I will say so if it happens.
- One day cannot prove a model is skilled. The main evidence is the backtest over three past winters
  (22,296 out-of-sample forecast rows, skill about +0.40 against the trailing base rate), and the model
  was chosen from six variants using those same winters, so the backtest is somewhat optimistic. Dec 25
  is the first fully clean test.
- Extra evidence: every day the model also forecasts tomorrow, and those forecasts are graded against NOAA
  (`data/predictions/nextday_scorecard.md`). They compare the model with the base rate only, because Kalshi
  lists Dec 25 only.

## Rules I am holding myself to

- No model changes after Dec 22. A retrain pull request opened after about Dec 21 is closed unmerged.
- The Kalshi price is a benchmark and is never an input to the model.
- The scorecard is published whichever way it goes, with all 11 stations shown, including the ones the
  model got wrong.
- Claims in posts are limited to what the scorecard's rule says. "Within noise" is not "beat the market".

## Hypothetical trades (not part of the win rule)

The scorecard also shows paper trades, with no real money: one contract per station where the model and the
market differ by at least 5 points, bought at the ask (YES) or at 1 minus the bid (NO), with an approximate
fee of 7% x price x (1 - price). The fee is an approximation, not Kalshi's exact schedule. Trades on stations
that share a weather system win or lose together, so the total says nothing about whether a strategy works.

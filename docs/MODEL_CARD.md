# Model card: will it snow on Christmas? (snowcast)

## What it does

For each of the 11 Kalshi settlement stations it outputs the probability of any new snow (a trace counts) on
Dec 25, 2026, refreshed daily. It is graded against the Kalshi market and the historical base rate.
Kalshi prices are a benchmark only and are never a model input.

## Intended use, and what it is not for

A portfolio project showing a forecasting pipeline with public, timestamped predictions. It is not a trading
tool and it is not financial advice. It forecasts one event at 11 airports and says nothing about other
places, days or kinds of weather.

## The models

| Slot | Model | Leads | Role |
|---|---|---|---|
| Champion (`current`) | Logistic regression on weather-model forecasts, station effects and the base rate | 1 to 6 days | Published |
| Fallback | Logistic regression with station effects only | 1 to 7 days | Published when the champion cannot run |
| Challenger | Gradient boosting | 1 to 6 days | Scored every day, never published |

Beyond 7 days out, the published number is the historical base rate. If a weather feed fails, the station
falls back to the next model, then to the base rate, and the dashboard labels which one it used.

## Inputs

- **Labels:** NOAA GHCN-Daily snowfall at each station, with Kalshi's rules (a trace counts, a missing value
  is not a "no").
- **Forecasts:** Open-Meteo archived forecasts one to seven days ahead (snowfall, precipitation, temperature),
  plus snowfall forecasts from four more weather models (ICON, GEM, UKMO and Meteo-France) for the champion.
  Training and live scoring use the same variables.
- **Base rate:** a trailing 15-winter share of Dec 25s with snow at the station.

## How it was evaluated

Skill is 1 - Brier(model) / Brier(base rate), where the base rate is the trailing 15-winter climatology. The
test is out of sample, on three past winters, with 22,296 forecast rows.

| Variant | Skill |
|---|---|
| A | +0.237 |
| B | +0.245, within noise of A |
| C | +0.275 |
| D | +0.303 |
| **E: logistic + multi-model (champion)** | **+0.400** |
| F: boosting + multi-model (challenger) | +0.402, within noise of E |

- The multi-model inputs improved on C by +0.125 (range +0.103 to +0.148).
- Champion skill by days ahead: 1 day +0.52, 2 days +0.49, 3 days +0.49, 4 days +0.38, 5 days +0.31,
  6 days +0.21.
- Calibration gap (average difference between predicted and observed rates by bin): champion 0.010, variant A
  0.037. The champion is slightly overconfident for forecasts around 65% to 80%.
- By winter: 2024 +0.353, 2025 +0.421, 2026 +0.689 (2026 is a partial winter).

## Known weaknesses

- **Seattle.** The pooled champion scores only +0.072 there, against +0.296 for the boosting challenger.
  Seattle's forecasts should be read with that in mind.
- **Selection bias.** The champion was chosen from six variants using the same three test winters, so the
  backtest is somewhat optimistic. Only the Dec 25 grading is a fully clean test.
- **Archived versus live forecasts.** Training uses archived forecasts. Live forecasts come from the same
  sources but have not been through a full season of grading.
- **Settlement source.** Kalshi settles on National Weather Service reports and the labels come from GHCN.
  They agree almost always, not always.
- **Registry gate.** A retrained model is promoted if its skill is above zero and strictly higher than the
  current one. There is no minimum margin, so a tiny gain can replace the champion. The freeze after Dec 22
  prevents this from mattering before Christmas.
- **Small final test.** One day and 11 stations that share weather systems cannot show skill by themselves.
  See `docs/GRADING_PLAN.md`.

## Monitoring

- Daily: validation of the prediction and price files (`python -m snowcast.validate`).
- Daily: forecasts for tomorrow are graded against NOAA (`data/predictions/nextday_scorecard.md`).
- The weather inputs the model sees each day are saved in `data/predictions/inputs.csv`, so a drift check
  against the training data can be added. It has not been built.
- Weekly: a retrain opens a pull request with a report, and CI checks it before it can be merged.

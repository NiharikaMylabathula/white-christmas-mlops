# ❄️ Will it snow on Christmas? (snowcast)

Every day until December 25, 2026, this pipeline forecasts the probability of snow on Christmas Day
at the 11 Kalshi weather stations, publishes the numbers with a timestamp, and grades itself against
the market.

**Target (Kalshi's definition):** YES if the station records any new snow on Dec 25 local time.
A trace counts. Snow already on the ground does not.

## How it works

| Piece | What it does |
|---|---|
| Labels | NOAA GHCN-Daily station records: did it snow (trace included)? |
| Features | Open-Meteo forecasts 1-7 days ahead from a best-match model plus ICON, GEM, UK Met Office and Météo-France; their agreement and spread are features |
| Prior | Trailing 15-winter climatology for the calendar day (never includes the winter being predicted) |
| Benchmark only | Kalshi prices. Never a model input, so the grading is fair |
| Champion | Logistic regression with station effects and multi-model features (leads 1-6) |
| Fallback | Station-effects logistic regression (lead 7, or when a weather feed is missing) |
| Shadow challenger | Gradient boosting on the champion's features. Scored daily, never published |
| Lead 8+ | Climatology (no measured skill, so nothing else is claimed) |

Skill = 1 - Brier(model) / Brier(climatology). Above 0 beats the historical base rate.

## Pipelines

- **CI** (`ci.yml`): lint and tests on every push.
- **Daily** (`daily.yml`): Kalshi snapshot, score today's forecast, append to the prediction log, commit.
  A feed outage degrades to the fallback or climatology and is labelled in the `source` column.
- **Weekly retrain** (`retrain.yml`): refetch data, backtest, run the registry gate, and open a pull
  request with the metrics if any model is promoted. Every promotion is reviewed and recorded.
- **Registry gate**: a model is promoted only if it beats climatology AND the model already in its slot.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ml]"
make test
make all
make predict
make experiments
```

`make all` downloads labels, archived forecasts and multi-model forecasts, builds the feature table and
trains the models. `make experiments` compares model variants with a block bootstrap.

## Dashboard

`app/streamlit_app.py` is a Streamlit page (today's odds vs the Kalshi market, map, countdown chart, model
registry, and a scoreboard that unlocks after Dec 25). It reads the CSV files from this repo on GitHub, so it
updates itself whenever the daily job commits.

```bash
pip install -e ".[app]"
make dashboard
```

Deploy free on Streamlit Community Cloud: new app, this repo, branch `main`, main file `app/streamlit_app.py`.

## Grading (after Dec 25)

`python -m snowcast.grade` (also `make grade`) compares the last forecasts with what NOAA recorded for Dec 25 and
writes `data/predictions/outcomes.csv` and `data/predictions/scorecard.md` (Brier scores for the model, the
Kalshi market and the base rate). A GitHub Actions workflow runs it daily from Dec 26 to Dec 31, because NOAA
sometimes reports a day or two late; stations NOAA has not reported stay pending and are never counted as "no snow".
Kalshi settles on the National Weather Service report. To grade a station exactly as Kalshi settled it, add a row
`station,snowed` to `data/predictions/outcomes_manual.csv`; manual rows win over NOAA.

## Files that cannot be rebuilt

`data/raw/kalshi_prices.csv` (Kalshi has no price history) and `data/predictions/` (the public record).
Never delete them.

## Known limitations

- Kalshi settles on The Weather Company's reports; labels here come from NOAA. They should almost
  always match, but differences are possible.
- Multi-model archives start around Jan 2024, so the champion is trained and tested on about two winters
  plus the current one. The backtest ranges are bootstrap ranges within those winters.
- Training uses archived forecasts while serving uses live ones. The daily log and shadow log are how
  any gap between backtest and live skill will show up.
- Seattle: the multi-model logistic model scored worse there than the simpler model in the backtest.
  It is published like the other stations and tracked.
- Forecasts beyond 7 days have no skill; those days publish the climatology.

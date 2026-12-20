# snowcast: every fix so far, in one place

Each entry says what you saw, why it happened, what changed, and how to tell it worked.

## 1. Weekly retrain: timeouts and silently skipped winters
Zip: snowcast-retrain-fix.zip (pushed as "Retrain: retry failed winters, fail on gaps, resume from cache")

- **What you saw:** the retrain ran 38 minutes and the log was full of ReadTimeouts. Some winters were
  "skipped" (for example KDCA was missing 2023-24), but the run still ended green.
- **Why:** Open-Meteo is slow from GitHub's servers. One timeout meant a winter was dropped, and the
  model was trained on data with holes without telling anyone.
- **Fix:**
  - Longer timeouts and 3 retries per request.
  - Winters that fail are retried in later passes, after a 60 second cool-down.
  - `--strict` makes the run FAIL and list the missing data, instead of training on holes.
  - Downloaded files are cached between runs.
- **Files:** `src/snowcast/ingest/openmeteo.py`, `multimodel.py`, `.github/workflows/retrain.yml`.
- **It worked if:** the log never says "skipped", and a run either finishes complete or fails loudly with
  an `INCOMPLETE DATA` list.

## 2. Weekly retrain: hit the 75-minute limit even with the cache
Zip: snowcast-incremental.zip

- **What you saw:** runs #2 and #3 failed after 1h16m at the fetch step.
- **Why:** the cached files stopped at Dec 15. The freshness check wanted files within 3 days of today,
  called them stale, and re-downloaded every winter from scratch.
- **Fix:** `--incremental` keeps the old file and downloads only the newest days (with a 7 day overlap),
  then merges. Archived forecasts for past winters never change, so there is nothing to re-download.
- **Files:** `openmeteo.py`, `multimodel.py`, `retrain.yml` (both fetch commands now use `--incremental`).
- **It worked if:** a retrain with a warm cache finishes the fetch in minutes, not an hour.

## 3. Daily pipeline: Kalshi blocked everything (run #7)
Zip: snowcast-daily-fix.zip

- **What you saw:** the "Daily pipeline" job failed in 29 seconds with `429 Too Many Requests` from Kalshi.
- **Why:** the Kalshi step had no retry. When it crashed, GitHub skipped the scoring and commit steps
  after it, so nothing got published that day. Kalshi is only the benchmark, so it should never have
  been able to stop the forecast.
- **Fix:**
  - Kalshi requests back off and retry on 429 or server errors, and wait 1 second between cities.
  - A city that still fails is skipped; the others are kept.
  - The Kalshi step is `continue-on-error`, so scoring still runs.
  - The commit step runs even if an earlier step failed.
- **Files:** `src/snowcast/ingest/kalshi.py`, `.github/workflows/daily.yml`.

## 4. Dashboard showed base rates for 5 cities ("feed gap")
Same zip as fix 3.

- **What you saw:** Detroit, Milwaukee, Boston, New York and DC showed exact historical base rates,
  and a fake "+20 pts" edge against the market.
- **Why:** each city's weather forecast got one attempt. A single failed request made that city
  fall back to the base rate.
- **Fix:**
  - Each forecast is retried 3 times (waiting 20, then 40 seconds) before falling back.
  - Fallback cards now say "no forecast today" and show no edge pill.
- **Files:** `src/snowcast/predict.py`, `app/dash_data.py`, `app/streamlit_app.py`.
- **It worked if:** after a manual "Daily pipeline" run, those cards show "Multi-model forecast" and
  not "Base rate (feed gap)".

## 5. Some cities still on the backup model (fallback_v1) after fix 4
Zip: snowcast-model-v2.zip

- **What you saw:** the daily run worked, but Detroit, Chicago and Washington, DC used `fallback_v1`.
- **Why:** the multi-model fetch never raised an error when its requests timed out; it just returned
  empty columns. So the retry from fix 4 never fired for it. Each failed request also waited up to
  3 minutes, 3 times over, which is why the scoring step took 8m 50s.
- **Fix:**
  - Live requests are smaller (9 days of forecast, not 16) and give up after 40 seconds, not 180.
  - A model that doesn't answer is asked again in up to 3 rounds. If none answer, the whole station
    is retried before it falls back.
  - The daily job runs a second time each day (about 3:47pm ET), as another chance.
  - `scikit-learn` is pinned to 1.10.x so the weekly retrain (which saves the models) and the daily
    job (which loads them) always use the same version. The first pin was 1.9.x, but the models in
    the repo had been saved on 1.10.0 by the retrain PR, so it was corrected to 1.10.x.
- **Files:** `ingest/openmeteo.py`, `ingest/multimodel.py`, `daily.yml`, `pyproject.toml`.
- **It worked if:** the next daily run's table shows `model_v2` for every station and the scoring
  step takes a couple of minutes.

## 6. Added on Dec 20, before the Dec 25 grading (new features, not fixes)
Zip: snowcast-plan-and-lock.zip

- **Grading plan** (`docs/GRADING_PLAN.md`): the win rule, written before the result exists.
- **Verdict on the scorecard** (`grade.py`): a bootstrap range for model minus market Brier, with the rule
  "better only if the whole range is below zero". Also a hypothetical paper-trade table (no real money).
- **Next-day forecasts** (`predict.py`, `nextday.py`): each daily run also forecasts tomorrow from the same
  download, and `nextday_scorecard.md` grades those against NOAA. This adds about 4 graded forecasts per
  station by Dec 25. Compared with the base rate only, because Kalshi lists Dec 25 only.
- **Dec 24 lock** (`lock.py`, `lock.yml`): a final forecast at 5pm ET, frozen with a SHA-256 and the git
  tag `final-forecast-2026-12-24`. On Dec 25 the daily run publishes nothing new.
- **Validation** (`validate.py`): sanity checks on the prediction and Kalshi files, run every day.
- **Input log** (`data/predictions/inputs.csv`): the weather numbers the model saw, for a later drift check.
- **Model card and architecture diagram** (`docs/MODEL_CARD.md`, `docs/ARCHITECTURE.md`).
- **Not built:** a drift report, a Dockerfile and Pandera. They could not be tested safely before Dec 25.

## Not fixes, but added along the way
- **Grading job** (snowcast-grading.zip): grades Dec 25 against NOAA on Dec 26 and writes the scorecard.
- **Evals** (snowcast-evals.zip): `make evals` checks for overfitting and writes `docs/EVALS.md`.

## Setup mistakes we cleaned up
- Commands run from the home folder instead of the project folder (files copied to the wrong place).
- Pushing as the wrong GitHub account (`gh auth switch --user NiharikaMylabathula`).
- A zip that overwrote your README edits. Later zips leave the README alone.
- `git log` stuck in the pager (press `q`; `git config --global core.pager cat`).

## What still needs doing on your side
1. Push snowcast-incremental.zip and snowcast-daily-fix.zip (see their commands above).
2. Run "Daily pipeline" by hand once and check the dashboard cards.
3. Run "Weekly retrain" by hand once to confirm the incremental fetch is fast.
4. Merge retrain PR #1 if you haven't yet, then `git pull`.
5. Freeze model changes around Dec 22. Close any retrain PR opened after about Dec 21 without merging.

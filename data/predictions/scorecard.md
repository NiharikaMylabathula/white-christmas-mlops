# Snowcast scorecard: snow on Dec 25, 2026

Graded 11 of 11 stations. Lower Brier score is better. The model's last forecast and the Kalshi market's last price are both from before the day began.

| station | snowed | model | market | base rate | Brier model | Brier market | Brier base |
|---|---|---|---|---|---|---|---|
| KBOS | no | 19% | 15% | 20% | 0.037 | 0.022 | 0.042 |
| KDCA | yes | 85% | 84% | 8% | 0.023 | 0.024 | 0.846 |
| KDEN | no | 36% | 14% | 26% | 0.129 | 0.018 | 0.069 |
| KDTW | yes | 27% | 68% | 47% | 0.536 | 0.106 | 0.284 |
| KMKE | yes | 20% | 26% | 44% | 0.634 | 0.548 | 0.314 |
| KMSP | no | 11% | 11% | 47% | 0.012 | 0.011 | 0.222 |
| KNYC | no | 22% | 31% | 14% | 0.047 | 0.093 | 0.019 |
| KORD | no | 17% | 22% | 34% | 0.029 | 0.048 | 0.114 |
| KPHL | yes | 30% | 83% | 11% | 0.484 | 0.029 | 0.798 |
| KPIT | yes | 90% | 86% | 46% | 0.009 | 0.018 | 0.294 |
| KSEA | no | 4% | 0% | 12% | 0.002 | 0.000 | 0.014 |

**Mean Brier:** model 0.176, market 0.083, base rate 0.274

## Did the model win?

The rule was fixed in advance (docs/GRADING_PLAN.md): resample the stations 10,000 times and take the 95% range of the average Brier difference. Negative means the model did better. It counts as better only if the whole range is below zero.

| comparison | mean difference | 95% range | stations | verdict |
|---|---|---|---|---|
| model - market | +0.093 | [+0.003, +0.206] | 11 | WORSE (the whole range is above zero) |
| model - base rate | -0.098 | [-0.286, +0.064] | 11 | within noise (the range includes zero) |

_Stations that share a weather system are not independent, so the real uncertainty is larger than this range shows._

## Hypothetical paper trades

No real money. One contract per station where the model and the market differed by at least 5 points, bought at the quoted price plus an approximate fee. Profit is per contract in dollars.

| station | side | price | edge | snowed | fee | profit |
|---|---|---|---|---|---|---|
| KDEN | YES | 0.160 | +0.224 | no | 0.009 | -0.169 |
| KDTW | NO | 0.420 | -0.407 | yes | 0.017 | -0.437 |
| KMKE | NO | 0.780 | -0.056 | yes | 0.012 | -0.792 |
| KNYC | NO | 0.730 | -0.089 | no | 0.014 | +0.256 |
| KORD | NO | 0.830 | -0.051 | no | 0.010 | +0.160 |
| KPHL | NO | 0.230 | -0.526 | yes | 0.012 | -0.242 |

**Total: -1.22 dollars on 6 contracts.** Trades that share a weather system win or lose together, so this is not evidence of a profitable strategy.

## By days ahead

Mean Brier on days where both the model and the market were logged (`n` = station-days).

| days ahead | n | model | market | base |
|---|---|---|---|---|
| 10 | 11 | 0.274 | 0.294 | 0.274 |
| 9 | 11 | 0.274 | 0.269 | 0.274 |
| 8 | 11 | 0.274 | 0.271 | 0.274 |
| 7 | 11 | 0.288 | 0.246 | 0.274 |
| 6 | 11 | 0.199 | 0.260 | 0.274 |
| 5 | 11 | 0.283 | 0.265 | 0.274 |
| 4 | 11 | 0.206 | 0.281 | 0.274 |
| 3 | 11 | 0.178 | 0.159 | 0.274 |
| 2 | 11 | 0.103 | 0.116 | 0.274 |
| 1 | 11 | 0.176 | 0.111 | 0.274 |

_Caveat: this is one weather outcome per city, so a few cities decide the result. Forecasts for the same night are strongly related, so the by-days-ahead rows are not independent tests. The model, the market and the base rate are scored on identical stations._

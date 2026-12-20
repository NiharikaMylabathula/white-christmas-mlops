# Architecture

```mermaid
flowchart LR
    subgraph SRC["Sources"]
        N["NOAA GHCN-Daily: snow labels"]
        O["Open-Meteo: archived and live forecasts"]
        M["ICON, GEM, UKMO, Meteo-France: snowfall forecasts"]
        K["Kalshi: market prices"]
    end

    subgraph TRAIN["Training, weekly"]
        F["Features: forecasts, base rate, station effects"]
        T["Train and backtest: logistic, fallback, boosting"]
        G{"Registry gate: skill above zero and above the current model"}
        R[("models folder: champion, fallback, challenger")]
    end

    subgraph DAILY["Daily"]
        P["Score today and tomorrow"]
        L[("predictions.csv, append only")]
        V["Validate files"]
        NG["Grade yesterday vs NOAA"]
    end

    subgraph END["Dec 24 and after"]
        LK["Lock final forecast: file, SHA-256, git tag"]
        GR["Grade Dec 25 vs NOAA, bootstrap verdict"]
    end

    D["Streamlit dashboard"]

    N --> F
    O --> F
    M --> F
    F --> T --> G -->|promote| R
    R --> P
    O --> P
    M --> P
    P --> L
    K --> L
    L --> V
    L --> NG
    N --> NG
    L --> LK --> GR
    N --> GR
    K --> GR
    L --> D
    K --> D
    GR --> D
```

## Automation (GitHub Actions)

| Workflow | When | What it does |
|---|---|---|
| CI | Every push and pull request | Lint and tests |
| Daily pipeline | 7:17am and 3:47pm ET | Kalshi snapshot, score today and tomorrow, grade yesterday, validate, commit |
| Weekly retrain | Sundays | Download only the newest days, retrain, open a pull request with the report |
| Lock final forecast | Dec 24, 5pm ET | One last forecast, freeze it, commit and tag |
| Grade Dec 25 | Dec 26 to 31 | Grade against NOAA and write the scorecard |

## Design choices

- **Append-only prediction log.** Every run adds timestamped rows and nothing is edited, so git history
  proves what was predicted and when.
- **Graceful degradation.** A failed feed moves a station to a simpler model or the base rate. It never
  stops the daily record.
- **Registry with a gate.** A retrained model replaces the current one only if it earns it, and only through
  a reviewed pull request.
- **Shadow model.** The challenger is scored every day but never published.
- **Kalshi is a benchmark only.** It is never a model input.

import json

import numpy as np
import pandas as pd

from snowcast import train
from snowcast.features import (
    FEATURES,
    add_features,
    climatology,
    date_key,
    season,
    station_table,
)


def _labeled(years=range(1991, 2021), rate=0.3, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31")
    return pd.DataFrame({"date": dates.date, "snow": (rng.random(len(dates)) < rate).astype(float)})


def _fc(dates):
    cols = {"date": dates}
    for lead in range(1, 8):
        cols[f"snowfall_previous_day{lead}_sum"] = 0.5
        cols[f"precipitation_previous_day{lead}_sum"] = 1.0
        cols[f"temperature_2m_previous_day{lead}_min"] = -3.0
        cols[f"temperature_2m_previous_day{lead}_max"] = 1.0
    return pd.DataFrame(cols)


def test_date_key_folds_leap_day():
    k = date_key(pd.Series(pd.to_datetime(["2024-02-29", "2024-12-25", "2025-02-28"])))
    assert k.tolist() == [228, 1225, 228]


def test_season_label():
    s = season(pd.Series(pd.to_datetime(["2025-12-25", "2026-02-10", "2026-11-05"])))
    assert s.tolist() == [2025, 2025, 2026]


def test_climatology_recovers_rate():
    clim = climatology(_labeled(rate=0.3))
    assert abs(clim.loc[1225] - 0.3) < 0.06
    assert clim.index.is_unique and len(clim) == 365


def test_station_table_shape_and_features():
    labeled = _labeled(years=range(1991, 2027))
    dates = pd.date_range("2025-12-01", "2025-12-10")
    t = station_table("KXXX", labeled, _fc(dates))
    assert len(t) == len(dates) * 7  # one row per day per lead
    assert set(FEATURES) <= set(t.columns) and t[FEATURES].notna().all().all()
    assert (t["season"] == 2025).all()
    assert abs(t["x_prior"].mean()) < 1.5  # logit of a ~0.3 prior is about -0.85
    assert t["prior_long"].notna().all()


def test_add_features_clips_prior():
    t = pd.DataFrame({"prior": [0.0, 1.0], "fc_snow": [0.0, 2.0], "fc_precip": [0.0, 1.0],
                      "fc_tmin": [0.0, 0.0], "fc_tmax": [1.0, 1.0], "lead": [1, 7]})
    out = add_features(t)
    assert np.isfinite(out["x_prior"]).all()
    assert out["x_any"].tolist() == [0.0, 1.0] and out["x_any_lead"].tolist() == [0.0, 7.0]


def _synthetic_table(seed=1):
    """Forecast snowfall genuinely predicts snow, so a working model must show positive skill."""
    rng = np.random.default_rng(seed)
    rows = []
    for season_ in (2023, 2024, 2025, 2026):
        n = 800
        truth = rng.random(n) < 0.3
        fc_snow = np.where(truth, rng.gamma(2.0, 1.0, n), rng.gamma(0.3, 0.2, n) * (rng.random(n) < 0.3))
        lead = rng.integers(1, 8, n)
        dates = pd.Timestamp(f"{season_}-11-01") + pd.to_timedelta(rng.integers(0, 150, n), unit="D")
        df = pd.DataFrame({"season": season_, "station": "KXXX", "date": dates,
                           "lead": lead, "snow": truth.astype(float), "prior": 0.3, "prior_long": 0.35,
                           "fc_snow": fc_snow, "fc_precip": fc_snow * 1.2, "fc_tmin": -2.0, "fc_tmax": 1.0})
        rows.append(add_features(df))
    return pd.concat(rows, ignore_index=True)


def test_backtest_beats_climatology_when_forecast_has_signal():
    table = _synthetic_table()
    bt = train.backtest(table)
    assert sorted(bt["season"].unique()) == [2024, 2025, 2026]  # first winter is train-only
    sc = train.scores(bt)
    assert sc["skill"] > 0.2 and sc["skill_vs_1991_2020"] > 0.2


def test_registry_gate(tmp_path):
    model = train.make_model()
    good = {"skill": 0.10, "brier_model": 0.18, "brier_clim": 0.20}
    worse = {"skill": 0.05, "brier_model": 0.19, "brier_clim": 0.20}
    better = {"skill": 0.15, "brier_model": 0.17, "brier_clim": 0.20}
    bad = {"skill": -0.02, "brier_model": 0.204, "brier_clim": 0.20}

    assert train.promote_if_better(model, bad, 100, tmp_path)[0] is False      # worse than climatology
    assert train.promote_if_better(model, good, 100, tmp_path)[0] is True      # first valid model
    assert train.promote_if_better(model, worse, 100, tmp_path)[0] is False    # worse than current
    assert train.promote_if_better(model, better, 100, tmp_path)[0] is True    # improves on current
    cur = json.loads((tmp_path / "current.json").read_text())
    assert cur["version"] == 2 and (tmp_path / "model_v2.joblib").exists()


def test_trailing_prior_never_sees_the_winter_it_predicts():
    from snowcast.features import trailing_climatology
    labeled = _labeled(years=range(1991, 2027), rate=0.0)  # no snow ever...
    labeled.loc[pd.to_datetime(labeled["date"]) >= "2025-07-01", "snow"] = 1.0  # ...until winter 2025
    assert trailing_climatology(labeled, 2025).loc[1225] == 0.0  # winter 2025 is excluded
    assert trailing_climatology(labeled, 2026).loc[1225] > 0.0   # but 2026's prior may use it


def test_registry_resets_when_benchmark_changes(tmp_path):
    model = train.make_model()
    (tmp_path / "current.json").write_text(json.dumps({"version": 3, "skill": 0.9, "benchmark": "old"}))
    metrics = {"skill": 0.05, "brier_model": 0.19, "brier_clim": 0.2}
    ok, _ = train.promote_if_better(model, metrics, 10, tmp_path)
    assert ok and json.loads((tmp_path / "current.json").read_text())["version"] == 1

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from snowcast import predict, train
from snowcast.config import load_config
from snowcast.features import MM_FEATURES, MM_SHORT, add_multimodel, add_station_dummies, model_features
from snowcast.ingest import multimodel as mm
from tests.test_experiments import _with_mm
from tests.test_model import _synthetic_table

CODES = sorted(s.code for s in load_config()[1])
TARGET = date(2026, 12, 25)


def _table():
    t = _with_mm(_synthetic_table())
    t["station"] = [CODES[i % len(CODES)] for i in range(len(t))]
    t.loc[t["lead"] == 7, MM_FEATURES] = np.nan  # the other models have no 7-day archive
    return add_station_dummies(t, CODES)


def _clim_df():
    keys = [d.month * 100 + d.day for d in pd.date_range("2001-01-01", "2001-12-31")]
    return pd.DataFrame({c: 0.25 for c in CODES}, index=pd.Index(keys, name="mmdd"))


def _climatology(path):
    _clim_df().to_csv(path / "climatology.csv")


def _fc(lat, lon, tz):
    return pd.DataFrame({"date": [TARGET], "snowfall_sum": [3.0], "precipitation_sum": [4.0],
                         "temperature_2m_min": [-4.0], "temperature_2m_max": [0.0]})


def _fc_mm(lat, lon, tz):
    return pd.DataFrame({"date": [TARGET], **{f"snow_{m}": [2.0 + i] for i, m in enumerate(MM_SHORT)}})


@pytest.fixture
def registry(tmp_path):
    t = _table()
    mm_rows = t.dropna(subset=MM_FEATURES)
    fe, fc = model_features(CODES, True), model_features(CODES, False)
    ok = {"skill": 0.3, "brier_model": 0.1, "brier_clim": 0.2}
    train.promote_if_better(train.make_model().fit(mm_rows[fe], mm_rows["snow"]), ok, 1, tmp_path,
                            slot="current", features=fe, max_lead=6)
    train.promote_if_better(train.make_model().fit(t[fc], t["snow"]), ok, 1, tmp_path,
                            slot="fallback", features=fc, max_lead=7)
    train.promote_if_better(train.make_hgb().fit(mm_rows[fe], mm_rows["snow"]), ok, 1, tmp_path,
                            slot="challenger", features=fe, max_lead=6, name="hgb")
    _climatology(tmp_path)
    return tmp_path


def test_champion_publishes_and_challenger_stays_in_the_shadow(registry, tmp_path):
    log = tmp_path / "log.csv"
    out = predict.run(today=date(2026, 12, 22), registry=registry, fetch=_fc, fetch_mm=_fc_mm, log=log)
    assert (out["source"] == "model_v1").all() and len(out) == 11
    shadow = pd.read_csv(tmp_path / "shadow_predictions.csv")
    assert (shadow["source"] == "challenger_v1").all() and len(shadow) == 11
    assert not shadow["p_snow"].equals(out["p_snow"])  # a different model, not a copy


def test_lead_7_uses_the_fallback_model(registry, tmp_path):
    out = predict.run(today=date(2026, 12, 18), registry=registry, fetch=_fc, fetch_mm=_fc_mm,
                      log=tmp_path / "log.csv")
    assert (out["lead"] == 7).all() and (out["source"] == "fallback_v1").all()
    assert not (tmp_path / "shadow_predictions.csv").exists()  # challenger can't run at lead 7


def test_multimodel_outage_degrades_to_fallback_not_a_crash(registry, tmp_path):
    def down(lat, lon, tz):
        raise RuntimeError("Open-Meteo multi-model request failed")
    out = predict.run(today=date(2026, 12, 22), registry=registry, fetch=_fc, fetch_mm=down,
                      log=tmp_path / "log.csv")
    assert (out["source"] == "fallback_v1").all()


def test_total_outage_publishes_climatology_and_still_logs(registry, tmp_path):
    def down(lat, lon, tz):
        raise RuntimeError("down")
    out = predict.run(today=date(2026, 12, 22), registry=registry, fetch=down, fetch_mm=down,
                      log=tmp_path / "log.csv")
    assert (out["source"] == "climatology_fallback").all() and (out["p_snow"] == 0.25).all()
    assert len(pd.read_csv(tmp_path / "log.csv")) == 11


def test_partial_model_outage_uses_remaining_members(registry, tmp_path):
    def three_models(lat, lon, tz):
        df = _fc_mm(lat, lon, tz)
        df["snow_mf"] = np.nan
        return df  # best-match + 3 models = 4 members, enough for the features
    out = predict.run(today=date(2026, 12, 22), registry=registry, fetch=_fc, fetch_mm=three_models,
                      log=tmp_path / "log.csv")
    assert (out["source"] == "model_v1").all()


def test_live_features_match_training_features():
    """The same function builds both, so the model sees identical inputs when serving."""
    vals = {f"snow_{m}": 1.0 + i for i, m in enumerate(MM_SHORT)}
    train_t = pd.DataFrame({"station": "KMSP", "date": pd.to_datetime(["2025-01-05"]), "lead": 3,
                            "fc_snow": [2.5]})
    mm_long = pd.DataFrame({"station": "KMSP", "date": pd.to_datetime(["2025-01-05"]), "lead": 3, **{
        k: [v] for k, v in vals.items()}})
    expected = add_multimodel(train_t, mm_long)[MM_FEATURES].iloc[0]
    fc = {"snowfall_sum": 2.5, "precipitation_sum": 1.0,
          "temperature_2m_min": -3.0, "temperature_2m_max": 0.0}
    got = predict.build_row("KMSP", CODES, 0.3, 3, fc, vals)[MM_FEATURES].iloc[0]
    assert np.allclose(expected.to_numpy(float), got.to_numpy(float))


def test_fetch_live_parses_suffixed_keys_and_survives_a_failed_model():
    def fake(url, params):
        if params["models"] == "gem_seamless":
            return None  # one model is down
        times = ["2026-12-24", "2026-12-25"]
        return {"daily": {"time": times, f"snowfall_sum_{params['models']}": [0.0, 4.0]}}
    df = mm.fetch_live(40.0, -73.0, "America/New_York", get=fake, wait=0)
    row = df[df["date"] == TARGET].iloc[0]
    assert row["snow_icon"] == 4.0 and row["snow_ukmo"] == 4.0 and np.isnan(row["snow_gem"])


def test_fetch_live_asks_a_silent_model_again_in_a_later_round():
    calls = {"gem": 0}

    def flaky(url, params):
        if params["models"] == "gem_seamless":
            calls["gem"] += 1
            if calls["gem"] < 3:
                return None
        return {"daily": {"time": ["2026-12-25"], f"snowfall_sum_{params['models']}": [4.0]}}
    df = mm.fetch_live(40.0, -73.0, "America/New_York", get=flaky, wait=0)
    assert calls["gem"] == 3 and df.iloc[0]["snow_gem"] == 4.0


def test_fetch_live_raises_when_every_model_is_silent():
    with pytest.raises(RuntimeError):
        mm.fetch_live(40.0, -73.0, "America/New_York", get=lambda url, params: None, wait=0)


def test_slots_are_independent(tmp_path):
    ok = {"skill": 0.3, "brier_model": 0.1, "brier_clim": 0.2}
    assert train.promote_if_better(train.make_model(), ok, 1, tmp_path, slot="current")[0]
    assert train.promote_if_better(train.make_model(), ok, 1, tmp_path, slot="fallback")[0]
    assert json.loads((tmp_path / "fallback.json").read_text())["version"] == 1
    assert not train.promote_if_better(train.make_model(), ok, 1, tmp_path, slot="fallback")[0]


def test_train_main_end_to_end_fills_all_three_slots(tmp_path, monkeypatch):
    clim = _clim_df()
    t = _table().drop(columns=[f"st_{c}" for c in CODES])
    monkeypatch.setattr(train, "MODELS", tmp_path / "models")
    monkeypatch.setattr(train, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(train, "build_table", lambda multimodel=False: t)
    monkeypatch.setattr(train, "multimodel_available", lambda: True)
    monkeypatch.setattr(train, "climatology_table", lambda year: clim)
    monkeypatch.setattr(train, "log_mlflow", lambda *a, **k: None)
    train.main()
    reg = tmp_path / "models"
    metas = {s: json.loads((reg / f"{s}.json").read_text()) for s in ("current", "fallback", "challenger")}
    assert metas["current"]["max_lead"] == 6 and metas["fallback"]["max_lead"] == 7
    assert "mm_agree" in metas["current"]["features"] and "mm_agree" not in metas["fallback"]["features"]
    assert (reg / "climatology.csv").exists() and (reg / "model_v1.joblib").exists()


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(predict, "RETRY_WAIT", 0)

from datetime import date

import pandas as pd
import pytest

from snowcast import predict, train
from snowcast.config import load_config
from tests.test_model import _synthetic_table


@pytest.fixture
def registry(tmp_path):
    table = _synthetic_table()
    model = train.make_model().fit(table[train.FEATURES], table["snow"])
    metrics = {"skill": 0.2, "brier_model": 0.1, "brier_clim": 0.2}
    train.promote_if_better(model, metrics, len(table), tmp_path)
    _, stations = load_config()
    keys = [d.month * 100 + d.day for d in pd.date_range("2001-01-01", "2001-12-31")]
    pd.DataFrame({s.code: 0.25 for s in stations}, index=pd.Index(keys, name="mmdd")).to_csv(
        tmp_path / "climatology.csv")
    return tmp_path


def _fake_fetch(lat, lon, tz):
    return pd.DataFrame({"date": [date(2026, 12, 25)], "snowfall_sum": [3.0], "precipitation_sum": [4.0],
                         "temperature_2m_min": [-4.0], "temperature_2m_max": [0.0]})


def test_far_out_uses_climatology_and_skips_the_api(registry, tmp_path):
    def boom(*a):
        raise AssertionError("forecast API must not be called at long lead")
    out = predict.run(today=date(2026, 12, 14), registry=registry, fetch=boom, log=tmp_path / "log.csv")
    assert (out["source"] == "climatology").all() and (out["p_snow"] == 0.25).all()
    assert (out["lead"] == 11).all()


def test_short_lead_uses_model(registry, tmp_path):
    log = tmp_path / "log.csv"
    out = predict.run(today=date(2026, 12, 22), registry=registry, fetch=_fake_fetch, log=log)
    assert (out["source"] == "model_v1").all()
    assert out["p_snow"].between(0, 1).all() and (out["p_snow"] != 0.25).any()
    assert len(out) == 11


def test_log_is_append_only(registry, tmp_path):
    log = tmp_path / "log.csv"
    predict.run(today=date(2026, 12, 14), registry=registry, fetch=_fake_fetch, log=log)
    predict.run(today=date(2026, 12, 15), registry=registry, fetch=_fake_fetch, log=log)
    df = pd.read_csv(log)
    assert len(df) == 22 and df["run_date"].nunique() == 2


def test_past_target_exits(registry, tmp_path):
    with pytest.raises(SystemExit):
        predict.run(today=date(2026, 12, 26), registry=registry, fetch=_fake_fetch, log=tmp_path / "log.csv")


def test_incomplete_forecast_falls_back_instead_of_crashing(registry, tmp_path):
    def gappy(lat, lon, tz):
        return pd.DataFrame({"date": [date(2026, 12, 25)], "snowfall_sum": [float("nan")],
                             "precipitation_sum": [1.0], "temperature_2m_min": [-4.0],
                             "temperature_2m_max": [0.0]})
    out = predict.run(today=date(2026, 12, 22), registry=registry, fetch=gappy, log=tmp_path / "log.csv")
    assert (out["source"] == "climatology_fallback").all() and (out["p_snow"] == 0.25).all()


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(predict, "RETRY_WAIT", 0)


def test_failed_forecast_is_retried_before_falling_back(registry, tmp_path):
    calls = {}

    def flaky(lat, lon, tz):
        calls[lat] = calls.get(lat, 0) + 1
        if calls[lat] < 3:
            raise RuntimeError("Open-Meteo forecast request failed")
        return _fake_fetch(lat, lon, tz)
    out = predict.run(today=date(2026, 12, 22), registry=registry, fetch=flaky, log=tmp_path / "log.csv")
    assert (out["source"] == "model_v1").all()
    assert all(n == 3 for n in calls.values())


def test_feed_that_never_recovers_still_publishes_the_base_rate(registry, tmp_path):
    def down(lat, lon, tz):
        raise RuntimeError("down")
    out = predict.run(today=date(2026, 12, 22), registry=registry, fetch=down, log=tmp_path / "log.csv")
    assert len(out) == 11 and (out["source"] == "climatology_fallback").all()

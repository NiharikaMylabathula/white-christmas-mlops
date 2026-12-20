import hashlib
from datetime import date

import pandas as pd

from snowcast import lock

TARGET = date(2026, 12, 25)


def _preds():
    rows = []
    for station, run, ts, src, p in [
            ("KMSP", "2026-12-23", "2026-12-23T12:00:00+00:00", "model_v2", 0.50),
            ("KMSP", "2026-12-24", "2026-12-24T12:00:00+00:00", "model_v2", 0.70),
            ("KMSP", "2026-12-25", "2026-12-25T12:00:00+00:00", "model_v2", 0.99),  # after the lock
            ("KNYC", "2026-12-24", "2026-12-24T12:00:00+00:00", "fallback_v1", 0.10),
            ("KSEA", "2026-12-23", "2026-12-23T12:00:00+00:00", "climatology_fallback", 0.12)]:
        rows.append(dict(run_at_utc=ts, run_date=run, target_date="2026-12-25", station=station, lead=1,
                         source=src, p_snow=p, climatology=0.2, model_version=2))
    return pd.DataFrame(rows)


def _kalshi():
    return pd.DataFrame([dict(fetched_at="2026-12-24T15:00:00+00:00", code="KMSP", ticker="a",
                              status="active", market_prob=0.40),
                         dict(fetched_at="2026-12-25T10:00:00+00:00", code="KMSP", ticker="a",
                              status="active", market_prob=0.95)])


def test_lock_takes_the_last_forecast_before_the_day_and_the_last_market_price():
    out = lock.build_lock(_preds(), _kalshi(), TARGET).set_index("station")
    assert out.loc["KMSP", "p_snow"] == 0.70 and out.loc["KMSP", "p_market"] == 0.40
    assert pd.isna(out.loc["KNYC", "p_market"])


def test_problems_flag_fallbacks_stale_rows_missing_stations_and_missing_prices():
    out = lock.build_lock(_preds(), _kalshi(), TARGET)
    text = "\n".join(lock.problems(out, ["KMSP", "KNYC", "KSEA", "KDEN"], TARGET))
    assert "KDEN: no forecast logged" in text
    assert "KSEA: the final row is a base rate" in text and "KSEA: last forecast is from 2026-12-23" in text
    assert "KNYC: used the backup model" in text and "KNYC: no Kalshi price" in text
    assert "KMSP" not in text


def _setup(monkeypatch, tmp_path):
    (tmp_path / "predictions.csv").write_text(_preds().to_csv(index=False))
    monkeypatch.setattr(lock, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(lock, "RAW", tmp_path)
    monkeypatch.setattr(lock, "FINAL", tmp_path / "final_forecast.csv")
    monkeypatch.setattr(lock, "NOTE", tmp_path / "LOCK.md")
    (tmp_path / "kalshi_prices.csv").write_text(_kalshi().to_csv(index=False))


def test_main_writes_the_file_and_a_matching_hash(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    assert lock.main(today=date(2026, 12, 24)) == 0
    digest = hashlib.sha256((tmp_path / "final_forecast.csv").read_bytes()).hexdigest()
    assert digest in (tmp_path / "LOCK.md").read_text()


def test_main_refuses_the_wrong_day_and_never_overwrites(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    assert lock.main(today=date(2026, 12, 20)) == 1 and not (tmp_path / "final_forecast.csv").exists()
    assert lock.main(today=date(2026, 12, 24)) == 0
    first = (tmp_path / "final_forecast.csv").read_text()
    (tmp_path / "predictions.csv").write_text(_preds().assign(p_snow=0.01).to_csv(index=False))
    assert lock.main(today=date(2026, 12, 24)) == 0
    assert (tmp_path / "final_forecast.csv").read_text() == first

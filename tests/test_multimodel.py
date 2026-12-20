import numpy as np
import pandas as pd

from snowcast.features import multimodel_long
from snowcast.ingest import multimodel as mm
from snowcast.ingest.openmeteo import _daily


def test_daily_keeps_all_missing_days_missing():
    times = pd.date_range("2025-01-01", periods=48, freq="h").strftime("%Y-%m-%dT%H:%M")
    snow = [0.1] * 24 + [np.nan] * 24  # day 2 has no data at all
    hourly = pd.DataFrame({"time": times, "snowfall_previous_day1": snow,
                           "precipitation_previous_day1": [0.2] * 48,
                           "temperature_2m_previous_day1": [-1.0] * 48})
    daily = _daily(hourly)
    assert abs(daily.loc[0, "snowfall_previous_day1_sum"] - 2.4) < 1e-9
    assert np.isnan(daily.loc[1, "snowfall_previous_day1_sum"])  # NOT silently zero


def test_fetch_model_handles_suffixed_columns_and_gaps():
    def fake_get(url, params):
        times = pd.date_range(params["start_date"], periods=48, freq="h").strftime("%Y-%m-%dT%H:%M")
        h = {"time": list(times)}
        for lead in range(1, 8):  # the API may append the model name to each column
            h[f"snowfall_previous_day{lead}_{params['models']}"] = [0.5] * 24 + [None] * 24
        return {"hourly": h}
    df = mm.fetch_model(40.0, -73.0, "America/New_York", "icon_seamless", "2024-01-01", "2024-03-31",
                        get=fake_get)
    assert {"date", "d1", "d7"} <= set(df.columns)
    assert df["d1"].notna().sum() == 1 and abs(df["d1"].dropna().iloc[0] - 12.0) < 1e-9


def test_multimodel_long_has_one_row_per_day_and_lead():
    wide = pd.DataFrame({"date": ["2025-01-01", "2025-01-02"]})
    for m in ("icon", "gem", "ukmo", "mf"):
        for lead in range(1, 8):
            wide[f"{m}_d{lead}"] = 1.0
    long = multimodel_long("KNYC", wide)
    assert len(long) == 2 * 7 and set(long["station"]) == {"KNYC"}


def test_incremental_multimodel_merges_new_days_into_the_saved_file(monkeypatch, tmp_path):
    import types
    monkeypatch.setattr(mm, "RAW", tmp_path)
    monkeypatch.setattr(mm, "time", types.SimpleNamespace(sleep=lambda s: None))
    st = types.SimpleNamespace(code="KXXX", lat=1.0, lon=1.0, tz="UTC")
    monkeypatch.setattr(mm, "load_config", lambda: (None, [st]))
    cols = {f"{m}_d{lead}": [1.0, 2.0] for m in mm.MODELS for lead in range(1, 8)}
    old = pd.DataFrame({"date": ["2024-01-01", "2026-11-30"], **cols})
    old.to_csv(tmp_path / "multimodel_KXXX.csv", index=False)
    asked = []

    def fake_fetch_model(lat, lon, tz, model, a, b):
        asked.append(a)
        out = pd.DataFrame({"date": ["2026-12-01"], **{f"d{lead}": [9.0] for lead in range(1, 8)}})
        out.attrs["missing"] = []
        return out
    monkeypatch.setattr(mm, "fetch_model", fake_fetch_model)
    assert mm.main("2024-01-01", "2026-12-10", strict=True, incremental=True) == 0
    assert set(asked) == {"2026-11-23"}  # one short request per model, not whole winters
    saved = pd.read_csv(tmp_path / "multimodel_KXXX.csv")
    assert saved["date"].tolist() == ["2024-01-01", "2026-11-30", "2026-12-01"]
    assert saved["icon_d1"].tolist() == [1.0, 2.0, 9.0]

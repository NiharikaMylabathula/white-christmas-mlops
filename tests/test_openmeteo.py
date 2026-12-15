import pandas as pd

from snowcast.ingest import openmeteo as om


def test_season_chunks_split_by_winter():
    chunks = om.season_chunks("2023-11-01", "2026-12-14")
    assert chunks[0] == ("2023-11-01", "2024-03-31")
    assert chunks[-1] == ("2026-11-01", "2026-12-14")
    assert len(chunks) == 4


def test_season_chunks_clip_to_start():
    assert om.season_chunks("2024-01-15", "2024-02-01") == [("2024-01-15", "2024-02-01")]


def test_fetch_previous_runs_combines_chunks(monkeypatch):
    def fake_get(url, params):
        times = pd.date_range(params["start_date"], periods=48, freq="h").strftime("%Y-%m-%dT%H:%M")
        return {"hourly": {"time": list(times), "snowfall_previous_day1": [0.1] * 48,
                           "precipitation_previous_day1": [0.2] * 48,
                           "temperature_2m_previous_day1": [-1.0] * 48}}
    monkeypatch.setattr(om, "_get", fake_get)
    df = om.fetch_previous_runs(40.0, -73.0, "America/New_York", "2023-11-01", "2024-12-31")
    assert len(df) == 4 and df["date"].is_unique  # 2 winters x 2 days
    assert abs(df["snowfall_previous_day1_sum"].iloc[0] - 2.4) < 1e-9

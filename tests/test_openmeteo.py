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


def _ok(params):
    times = pd.date_range(params["start_date"], periods=24, freq="h").strftime("%Y-%m-%dT%H:%M")
    return {"hourly": {"time": list(times), "snowfall_previous_day1": [0.1] * 24,
                       "precipitation_previous_day1": [0.2] * 24,
                       "temperature_2m_previous_day1": [-1.0] * 24}}


def test_failed_winter_is_retried_in_a_later_pass(monkeypatch):
    monkeypatch.setattr(om, "COOLDOWN", 0)
    calls = {"n": 0}

    def flaky(url, params):
        calls["n"] += 1
        return None if calls["n"] == 1 else _ok(params)  # the very first request fails
    monkeypatch.setattr(om, "_get", flaky)
    df = om.fetch_previous_runs(40.0, -73.0, "America/New_York", "2023-11-01", "2024-12-31")
    assert df.attrs["missing"] == [] and len(df) == 2


def test_permanent_failure_is_reported_as_missing(monkeypatch):
    monkeypatch.setattr(om, "COOLDOWN", 0)
    def only_2023_fails(url, params):
        return None if params["start_date"].startswith("2023") else _ok(params)
    monkeypatch.setattr(om, "_get", only_2023_fails)
    df = om.fetch_previous_runs(40.0, -73.0, "America/New_York", "2023-11-01", "2024-12-31")
    assert df.attrs["missing"] == [("2023-11-01", "2024-03-31")]


def test_strict_main_fails_and_saves_nothing_incomplete(monkeypatch, tmp_path):
    import types
    monkeypatch.setattr(om, "COOLDOWN", 0)
    monkeypatch.setattr(om, "RAW", tmp_path)
    st = types.SimpleNamespace(code="KXXX", lat=1.0, lon=1.0, tz="UTC")
    monkeypatch.setattr(om, "load_config", lambda: (None, [st]))
    monkeypatch.setattr(om, "_get", lambda url, params: None)
    assert om.main("2023-11-01", "2024-02-01", strict=True) == 1
    assert not list(tmp_path.glob("prevruns_*.csv"))


def test_resume_skips_a_station_that_is_already_fresh(monkeypatch, tmp_path):
    import types
    monkeypatch.setattr(om, "RAW", tmp_path)
    st = types.SimpleNamespace(code="KXXX", lat=1.0, lon=1.0, tz="UTC")
    monkeypatch.setattr(om, "load_config", lambda: (None, [st]))
    pd.DataFrame({"date": ["2024-01-30", "2024-01-31"]}).to_csv(tmp_path / "prevruns_KXXX.csv", index=False)

    def boom(*a, **k):
        raise AssertionError("should not fetch")
    monkeypatch.setattr(om, "fetch_previous_runs", boom)
    assert om.main("2023-11-01", "2024-02-01", strict=True, resume=True) == 0
    assert om.is_fresh(tmp_path / "prevruns_KXXX.csv", "2024-02-01")
    assert not om.is_fresh(tmp_path / "prevruns_KXXX.csv", "2024-06-01")


def test_tail_start_resumes_a_week_before_the_last_saved_day():
    old = pd.DataFrame({"date": ["2023-11-01", "2026-12-15"], "x": [1, 2]})
    assert om.tail_start(old, "2023-11-01") == "2026-12-08"


def test_tail_start_refuses_a_file_that_does_not_reach_back_far_enough():
    old = pd.DataFrame({"date": ["2025-11-01", "2026-12-15"], "x": [1, 2]})
    assert om.tail_start(old, "2023-11-01") is None
    assert om.tail_start(pd.DataFrame(), "2023-11-01") is None


def test_merge_tail_keeps_old_rows_and_lets_new_rows_win_on_overlap():
    import datetime as dt
    old = pd.DataFrame({"date": ["2026-12-13", "2026-12-14", "2026-12-15"], "x": [1.0, 2.0, 3.0]})
    new = pd.DataFrame({"date": [dt.date(2026, 12, 15), dt.date(2026, 12, 16)], "x": [30.0, 40.0]})
    out = om.merge_tail(old, new)
    assert out["date"].tolist() == ["2026-12-13", "2026-12-14", "2026-12-15", "2026-12-16"]
    assert out["x"].tolist() == [1.0, 2.0, 30.0, 40.0]


def test_incremental_main_downloads_only_the_new_days_and_keeps_history(monkeypatch, tmp_path):
    import types
    monkeypatch.setattr(om, "RAW", tmp_path)
    st = types.SimpleNamespace(code="KXXX", lat=1.0, lon=1.0, tz="UTC")
    monkeypatch.setattr(om, "load_config", lambda: (None, [st]))
    pd.DataFrame({"date": ["2023-11-01", "2026-11-30"], "snowfall_previous_day1_sum": [1.0, 2.0]}).to_csv(
        tmp_path / "prevruns_KXXX.csv", index=False)
    asked = {}

    def fake(lat, lon, tz, a, b):
        asked["start"] = a
        out = pd.DataFrame({"date": ["2026-12-01", "2026-12-02"], "snowfall_previous_day1_sum": [5.0, 6.0]})
        out.attrs["missing"] = []
        return out
    monkeypatch.setattr(om, "fetch_previous_runs", fake)
    assert om.main("2023-11-01", "2026-12-10", strict=True, incremental=True) == 0
    assert asked["start"] == "2026-11-23"
    saved = pd.read_csv(tmp_path / "prevruns_KXXX.csv")
    assert saved["date"].tolist() == ["2023-11-01", "2026-11-30", "2026-12-01", "2026-12-02"]

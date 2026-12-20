import types
from datetime import UTC, date, datetime

import pandas as pd

from snowcast import nextday as nd

TODAY = date(2026, 12, 24)
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


def st(code):
    return types.SimpleNamespace(code=code, ghcn_id=f"ID_{code}")


def _preds():
    rows = []
    for day, run, p in [("2026-12-22", "2026-12-21", 0.30), ("2026-12-22", "2026-12-21", 0.40),
                        ("2026-12-23", "2026-12-22", 0.10), ("2026-12-24", "2026-12-23", 0.90)]:
        for station in ("KMSP", "KNYC"):
            rows.append(dict(run_at_utc=f"{run}T12:00:00+00:00" if p != 0.40 else f"{run}T20:00:00+00:00",
                             run_date=run, target_date=day, station=station, lead=1, source="model_v2",
                             p_snow=p, climatology=0.25, model_version=2))
    return pd.DataFrame(rows)


def noaa(**snow):
    """snow = {date: value}; a value of None leaves the day out (NOAA has not reported it)."""
    days = {d: v for d, v in snow.items() if v is not None}
    return pd.DataFrame({"DATE": list(days), "SNOW": list(days.values()),
                         "SNOW_ATTRIBUTES": [""] * len(days)})


def fetch(ghcn_id, start):
    return noaa(**{"2026-12-22": 5.0, "2026-12-23": 0.0, "2026-12-24": None})


def test_latest_forecast_per_day_is_kept():
    f = nd.latest_forecasts(_preds()).set_index(["station", "target_date"])
    assert f.loc[("KMSP", "2026-12-22"), "p_snow"] == 0.40


def test_only_finished_days_with_a_noaa_value_are_graded():
    out = nd.grade_nextday(_preds(), [st("KMSP"), st("KNYC")], TODAY, fetch=fetch, now=NOW)
    assert sorted(out["target_date"].unique()) == ["2026-12-22", "2026-12-23"]   # Dec 24 is not over yet
    assert out.set_index(["station", "target_date"]).loc[("KMSP", "2026-12-22"), "snowed"] == 1
    assert len(out) == 4


def test_graded_rows_are_kept_and_not_fetched_again():
    first = nd.grade_nextday(_preds(), [st("KMSP"), st("KNYC")], TODAY, fetch=fetch, now=NOW)

    def boom(ghcn_id, start):
        raise AssertionError("already graded, no need to ask NOAA again")
    again = nd.grade_nextday(_preds(), [st("KMSP"), st("KNYC")], TODAY, fetch=boom, existing=first, now=NOW)
    assert len(again) == len(first)


def test_noaa_outage_leaves_forecasts_pending():
    def down(ghcn_id, start):
        raise RuntimeError("down")
    out = nd.grade_nextday(_preds(), [st("KMSP")], TODAY, fetch=down, now=NOW)
    assert out.empty


def test_scorecard_reports_skill_against_the_base_rate():
    out = nd.grade_nextday(_preds(), [st("KMSP"), st("KNYC")], TODAY, fetch=fetch, now=NOW)
    d = nd.scored(_preds(), out).set_index(["station", "target_date"])
    assert abs(d.loc[("KMSP", "2026-12-22"), "brier_model"] - 0.36) < 1e-9       # (0.4 - 1)^2
    assert abs(d.loc[("KMSP", "2026-12-23"), "brier_base"] - 0.0625) < 1e-9      # 0.25^2
    text = nd.render(_preds(), out)
    assert "Overall" in text and "no market comparison" in text


def test_empty_scorecard_says_so():
    assert "Nothing is graded yet" in nd.render(_preds(), pd.DataFrame(columns=nd.COLUMNS))

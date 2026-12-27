import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import dash_data as dd  # noqa: E402


def _preds():
    rows = []
    for run_date, src, p in [("2026-12-20", "climatology", 0.40), ("2026-12-21", "model_v1", 0.55),
                             ("2026-12-21", "model_v1", 0.60)]:  # two runs the same day: keep the later one
        rows.append(dict(run_at_utc=f"{run_date}T12:{len(rows):02d}:00+00:00", run_date=run_date,
                         target_date="2026-12-25", station="KMSP", lead=25 - int(run_date[-2:]),
                         source=src, p_snow=p, climatology=0.40, model_version=1))
    rows.append(dict(run_at_utc="2026-12-21T12:30:00+00:00", run_date="2026-12-21", target_date="2026-12-25",
                     station="KNYC", lead=4, source="fallback_v1", p_snow=0.2, climatology=0.14, model_version=1))
    return pd.DataFrame(rows)


def _kalshi():
    return pd.DataFrame([
        dict(fetched_at="2026-12-20T12:00:00+00:00", code="KMSP", ticker="a", status="active", market_prob=0.30),
        dict(fetched_at="2026-12-21T12:00:00+00:00", code="KMSP", ticker="a", status="active", market_prob=0.45),
        dict(fetched_at="2026-12-21T12:00:00+00:00", code="KNYC", ticker="b", status="active", market_prob=0.10),
    ])


def test_latest_prediction_and_market_take_the_most_recent_row():
    latest = dd.latest_predictions(_preds()).set_index("station")
    assert latest.loc["KMSP", "p_snow"] == 0.60 and len(latest) == 2
    market = dd.latest_market(_kalshi()).set_index("station")
    assert market.loc["KMSP", "p_market"] == 0.45  # not the older 0.30


def test_compare_computes_edge_and_labels_sources():
    stations = pd.DataFrame({"station": ["KMSP", "KNYC", "KSEA"], "city": ["Minneapolis", "New York", "Seattle"],
                             "lat": [1, 2, 3], "lon": [1, 2, 3]})
    t = dd.compare(dd.latest_predictions(_preds()), dd.latest_market(_kalshi()), stations)
    row = t.set_index("station")
    assert abs(row.loc["KMSP", "edge"] - 0.15) < 1e-9
    assert row.loc["KMSP", "label"] == "Multi-model forecast"
    assert row.loc["KNYC", "label"] == "Backup forecast model"
    assert pd.isna(row.loc["KSEA", "p_model"])  # a station with no row yet must not crash the page


def test_source_labels_and_forecast_mode():
    assert dd.source_label("climatology") == "Historical base rate"
    assert dd.source_label("climatology_fallback") == "Base rate (feed gap)"
    base = pd.DataFrame({"source": ["climatology"] * 3, "lead": [10] * 3})
    assert dd.forecast_mode(base)[0] == "Base rates" and "4 days" in dd.forecast_mode(base)[1]
    live = pd.DataFrame({"source": ["model_v1", "climatology"], "lead": [3, 3]})
    assert dd.forecast_mode(live)[0] == "Live forecasts"


def test_snow_tier_covers_every_range():
    assert "Snow globe" in dd.snow_tier(0.8) and "Good odds" in dd.snow_tier(0.4)
    assert "flurry" in dd.snow_tier(0.2) and "Long shot" in dd.snow_tier(0.05)
    assert "Waiting" in dd.snow_tier(float("nan"))


def test_countdown_never_goes_negative():
    target = date(2026, 12, 25)
    assert dd.countdown(target, datetime(2026, 12, 15, 5, 0, tzinfo=UTC)) == (10, 0)
    assert dd.countdown(target, datetime(2026, 12, 27, tzinfo=UTC)) == (0, 0)


def test_trend_keeps_one_row_per_station_and_day():
    t = dd.trend(_preds())
    assert len(t[t["station"] == "KMSP"]) == 2 and t["run_date"].dtype.kind == "M"
    assert not dd.market_trend(_kalshi()).empty


def test_scorecard_is_none_until_outcomes_exist_then_grades_all_three_forecasters():
    assert dd.scorecard(None, _preds(), _kalshi(), date(2026, 12, 25)) is None
    outcomes = pd.DataFrame({"station": ["KMSP", "KNYC"], "snowed": [1, 0]})
    s = dd.scorecard(outcomes, _preds(), _kalshi(), date(2026, 12, 25)).set_index("station")
    assert abs(s.loc["KMSP", "brier_model"] - (0.6 - 1) ** 2) < 1e-9
    assert abs(s.loc["KMSP", "brier_market"] - (0.45 - 1) ** 2) < 1e-9
    assert abs(s.loc["KNYC", "brier_base"] - 0.14**2) < 1e-9


def test_dashboard_renders_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    root = tmp_path
    (root / "config").mkdir()
    (root / "config" / "stations.yaml").write_text((APP.parent / "config" / "stations.yaml").read_text())
    for d in ("data/predictions", "data/raw", "models"):
        (root / d).mkdir(parents=True)
    stations = dd.load_stations()["station"].tolist()
    rows = [dict(run_at_utc="2026-12-15T12:00:00+00:00", run_date="2026-12-15", target_date="2026-12-25",
                 station=s, lead=10, source="climatology", p_snow=0.3, climatology=0.3, model_version=1)
            for s in stations]
    pd.DataFrame(rows).to_csv(root / "data/predictions/predictions.csv", index=False)
    (root / "models" / "current.json").write_text(json.dumps(
        dict(version=1, model="logistic", skill=0.4, trained_at="2026-12-15T00:00:00+00:00")))
    monkeypatch.setenv("SNOWCAST_SOURCE", "local")
    monkeypatch.setenv("SNOWCAST_ROOT", str(root))
    monkeypatch.delitem(sys.modules, "dash_data", raising=False)  # re-read the env vars
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    sys.modules.pop("dash_data", None)
    sys.path.insert(0, str(APP))


def test_base_rate_fallback_cards_show_no_edge():
    preds = _preds().copy()
    preds.loc[preds["station"] == "KNYC", "source"] = "climatology_fallback"
    stations = pd.DataFrame({"station": ["KMSP", "KNYC"], "city": ["Minneapolis", "New York"],
                             "lat": [1, 2], "lon": [1, 2]})
    t = dd.compare(dd.latest_predictions(preds), dd.latest_market(_kalshi()), stations).set_index("station")
    assert pd.isna(t.loc["KNYC", "edge"]) and pd.notna(t.loc["KMSP", "edge"])


def test_settled_market_rows_and_post_event_quotes_are_ignored():
    k = pd.concat([_kalshi(), pd.DataFrame([
        dict(fetched_at="2026-12-26T00:39:00+00:00", code="KMSP", ticker="a", status="active", market_prob=0.995),
        dict(fetched_at="2026-12-26T17:43:00+00:00", code="KMSP", ticker="a", status="finalized", market_prob=0.5),
        dict(fetched_at="2026-12-26T17:43:00+00:00", code="KNYC", ticker="b", status="finalized", market_prob=0.5)])])
    target = date(2026, 12, 25)
    m = dd.latest_market(k, target).set_index("station")
    assert m.loc["KMSP", "p_market"] == 0.45 and m.loc["KNYC", "p_market"] == 0.10  # the last real pre-event quotes
    assert dd.latest_market(k).set_index("station").loc["KMSP", "p_market"] == 0.995  # no target: active rows only
    assert dd.market_trend(k, target)["p_market"].max() < 0.5 + 1e-9
    assert dd.latest_market(k[k["status"] == "finalized"], target).empty


def test_final_predictions_ignore_runs_on_or_after_the_target_day():
    p = pd.concat([_preds(), pd.DataFrame([dict(
        run_at_utc="2026-12-26T12:00:00+00:00", run_date="2026-12-26", target_date="2026-12-25", station="KMSP",
        lead=-1, source="model_v2", p_snow=0.99, climatology=0.4, model_version=2)])])
    f = dd.final_predictions(p, date(2026, 12, 25)).set_index("station")
    assert f.loc["KMSP", "p_snow"] == 0.60


def test_event_started_and_markdown_section_helpers():
    t = date(2026, 12, 25)
    assert not dd.event_started(t, datetime(2026, 12, 25, 4, 59, tzinfo=UTC))
    assert dd.event_started(t, datetime(2026, 12, 25, 5, 0, tzinfo=UTC))
    md = "# T\n\n## Did the model win?\n\nverdict row\n\n## Other\n\nx\n"
    assert dd.md_section(md, "Did the model win?") == "verdict row"
    assert dd.md_section(md, "Missing") is None and dd.md_section(None, "x") is None


def test_dashboard_renders_after_the_event_with_settled_market_rows(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    root = tmp_path
    (root / "config").mkdir()
    cfg = (APP.parent / "config" / "stations.yaml").read_text()
    cfg = "\n".join("target_date: \"2020-12-25\"" if ln.startswith("target_date") else ln for ln in cfg.splitlines())
    (root / "config" / "stations.yaml").write_text(cfg)
    for d in ("data/predictions", "data/raw", "models"):
        (root / d).mkdir(parents=True)
    stations = dd.load_stations()["station"].tolist()
    pd.DataFrame([dict(run_at_utc="2020-12-24T12:00:00+00:00", run_date="2020-12-24", target_date="2020-12-25",
                       station=s, lead=1, source="model_v2", p_snow=0.4, climatology=0.3, model_version=2)
                  for s in stations]).to_csv(root / "data/predictions/predictions.csv", index=False)
    pd.DataFrame([dict(fetched_at=f, code=s, ticker="t", status=st_, yes_bid=b, yes_ask=a, market_prob=(a + b) / 2)
                  for s in stations
                  for f, st_, b, a in (("2020-12-24T20:00:00+00:00", "active", 0.3, 0.4),
                                       ("2020-12-26T20:00:00+00:00", "finalized", 0.0, 1.0))]
                 ).to_csv(root / "data/raw/kalshi_prices.csv", index=False)
    (root / "models" / "current.json").write_text(json.dumps(
        dict(version=2, model="logistic", skill=0.4, trained_at="2026-12-16T00:00:00+00:00")))
    monkeypatch.setenv("SNOWCAST_SOURCE", "local")
    monkeypatch.setenv("SNOWCAST_ROOT", str(root))
    monkeypatch.delitem(sys.modules, "dash_data", raising=False)
    import streamlit as st
    st.cache_data.clear()  # the app caches its CSV reads across runs in one process
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    page = " ".join(m.value for m in at.markdown)
    assert "Market 35%" in page and "Market 50%" not in page  # last real quote, not the settled 50%
    assert "The final odds" in page and "Grading in progress" in page and "1 day out" in page
    sys.modules.pop("dash_data", None)
    sys.path.insert(0, str(APP))

import sys
import types
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from snowcast import grade as g

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import dash_data as dd  # noqa: E402

TARGET = date(2026, 12, 25)
NOW = datetime(2026, 12, 27, 14, 0, tzinfo=UTC)


def noaa(snow, attrs=""):
    return pd.DataFrame({"DATE": ["2026-12-24", "2026-12-25"], "SNOW": [0.0, snow],
                         "SNOW_ATTRIBUTES": ["", attrs]})


def st(code):
    return types.SimpleNamespace(code=code, ghcn_id=f"ID_{code}")


def test_label_for_trace_counts_as_snow():
    assert g.label_for(noaa(0.0, "T,,W,2400"), TARGET) == (1, 0.0)


def test_label_for_zero_and_real_snow():
    assert g.label_for(noaa(0.0), TARGET)[0] == 0
    assert g.label_for(noaa(12.0), TARGET)[0] == 1


def test_label_for_missing_or_flagged_is_pending_not_no_snow():
    assert g.label_for(noaa(np.nan), TARGET) is None
    assert g.label_for(noaa(0.0, ",G,S,"), TARGET) is None  # failed a NOAA quality check
    assert g.label_for(noaa(0.0).iloc[:1], TARGET) is None  # the day is not in the file yet


def test_grade_keeps_pending_stations_out_and_never_regrades():
    feeds = {"ID_KMSP": noaa(5.0), "ID_KNYC": noaa(np.nan), "ID_KBOS": noaa(0.0)}
    calls = []

    def fetch(ghcn_id, start):
        calls.append(ghcn_id)
        if ghcn_id == "ID_KBOS":
            raise ConnectionError("down")
        return feeds[ghcn_id]
    out = g.grade([st("KMSP"), st("KNYC"), st("KBOS")], TARGET, fetch=fetch, now=NOW)
    assert list(out["station"]) == ["KMSP"] and out["snowed"].tolist() == [1]
    calls.clear()  # second run: KMSP is final and is not fetched again
    out2 = g.grade([st("KMSP"), st("KNYC")], TARGET, fetch=fetch, existing=out, now=NOW)
    assert "ID_KMSP" not in calls and out2["station"].tolist() == ["KMSP"]


def test_manual_rows_override_noaa():
    manual = pd.DataFrame({"station": ["KMSP"], "snowed": [0]})
    out = g.grade([st("KMSP")], TARGET, fetch=lambda i, s: noaa(5.0), manual=manual, now=NOW)
    assert out["snowed"].tolist() == [0] and out["source"].tolist() == ["manual"]


def _preds():
    rows = []
    data = [("KMSP", "2026-12-23", 2, 0.50, 0.40), ("KMSP", "2026-12-24", 1, 0.80, 0.40),
            ("KNYC", "2026-12-23", 2, 0.20, 0.14), ("KNYC", "2026-12-24", 1, 0.10, 0.14),
            ("KMSP", "2026-12-25", 0, 0.99, 0.40)]  # the day-of run must be ignored
    for station, day, lead, p, base in data:
        rows.append(dict(run_at_utc=f"{day}T12:17:00+00:00", run_date=day, target_date="2026-12-25",
                         station=station, lead=lead, source="model_v1", p_snow=p, climatology=base,
                         model_version=1))
    return pd.DataFrame(rows)


def _kalshi():
    rows = []
    for station, day, p in [("KMSP", "2026-12-23", 0.60), ("KMSP", "2026-12-24", 0.70),
                            ("KNYC", "2026-12-23", 0.10), ("KNYC", "2026-12-24", 0.12),
                            ("KMSP", "2026-12-25", 0.95)]:
        rows.append(dict(fetched_at=f"{day}T12:10:00+00:00", code=station, ticker="t", status="active",
                         market_prob=p))
    return pd.DataFrame(rows)


def _outcomes():
    return pd.DataFrame({"station": ["KMSP", "KNYC"], "snowed": [1, 0]})


def test_final_table_scores_model_market_and_base():
    t = g.final_table(_outcomes(), _preds(), _kalshi(), TARGET).set_index("station")
    assert abs(t.loc["KMSP", "brier_model"] - 0.04) < 1e-9      # (0.8 - 1)^2
    assert abs(t.loc["KMSP", "brier_market"] - 0.09) < 1e-9     # (0.7 - 1)^2, not the Dec 25 price
    assert abs(t.loc["KNYC", "brier_base"] - 0.14**2) < 1e-9


def test_final_table_matches_the_dashboard_scoreboard():
    mine = g.final_table(_outcomes(), _preds(), _kalshi(), TARGET).set_index("station")
    theirs = dd.scorecard(_outcomes(), _preds(), _kalshi(), TARGET).set_index("station")
    for col in ("brier_model", "brier_market", "brier_base"):
        assert np.allclose(mine[col], theirs.loc[mine.index, col])


def test_by_lead_uses_same_day_market_price():
    t = g.by_lead(_outcomes(), _preds(), _kalshi(), TARGET).set_index("lead")
    assert t.loc[1, "n"] == 2 and abs(t.loc[1, "model"] - (0.04 + 0.01) / 2) < 1e-9
    assert abs(t.loc[2, "market"] - ((0.6 - 1) ** 2 + 0.1**2) / 2) < 1e-9
    assert 0 not in t.index


def test_render_says_when_partial_and_lists_the_mean_brier():
    md = g.render(_outcomes().iloc[:1], _preds(), _kalshi(), TARGET, n_stations=11)
    assert "Graded 1 of 11" in md and "partial" in md and "Mean Brier" in md


def test_main_is_a_noop_before_the_day_is_over(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "OUTCOMES", tmp_path / "outcomes.csv")
    assert g.main(today=TARGET) == 0 and not (tmp_path / "outcomes.csv").exists()


def test_bootstrap_is_repeatable_and_verdict_follows_the_range():
    better = pd.Series([-0.05, -0.04, -0.06, -0.05, -0.04, -0.05, -0.06, -0.05])
    a, b = g.paired_bootstrap(better), g.paired_bootstrap(better)
    assert a == b and a[2] < 0 and g.verdict(a).startswith("BETTER")
    worse = g.paired_bootstrap(-better)
    assert g.verdict(worse).startswith("WORSE")
    mixed = g.paired_bootstrap(pd.Series([-0.3, 0.3, -0.2, 0.2, -0.1, 0.1, 0.0, 0.05]))
    assert g.verdict(mixed).startswith("within noise")


def test_too_few_stations_gives_no_verdict():
    assert g.paired_bootstrap(pd.Series([-0.1, -0.2, -0.3])) is None
    assert g.verdict(None).startswith("no verdict")


def _quotes_table():
    t = pd.DataFrame({"station": ["KMSP", "KNYC", "KSEA"], "outcome": [1, 0, 1],
                      "p_snow": [0.80, 0.10, 0.40], "p_market": [0.50, 0.30, 0.38]})
    q = pd.DataFrame({"station": ["KMSP", "KNYC", "KSEA"], "bid": [0.48, 0.28, 0.36],
                      "ask": [0.52, 0.32, 0.40]})
    return t, q


def test_paper_trades_buy_the_right_side_and_skip_small_edges():
    t, q = _quotes_table()
    out = g.paper_trades(t, q).set_index("station")
    assert set(out.index) == {"KMSP", "KNYC"}                 # KSEA edge is only 2 points
    assert out.loc["KMSP", "side"] == "YES" and abs(out.loc["KMSP", "price"] - 0.52) < 1e-9
    assert out.loc["KNYC", "side"] == "NO" and abs(out.loc["KNYC", "price"] - 0.72) < 1e-9
    fee = 0.07 * 0.52 * 0.48
    assert abs(out.loc["KMSP", "profit"] - (1 - 0.52 - fee)) < 1e-9
    assert out.loc["KNYC", "profit"] > 0                      # no snow, and we held NO


def test_render_has_the_verdict_and_paper_trade_sections():
    preds, kal = _preds(), _kalshi()
    text = g.render(_outcomes(), preds, kal, TARGET, 11)
    assert "Did the model win?" in text and "no verdict" in text      # only 2 stations graded
    assert "Hypothetical paper trades" in text and "No station qualified" in text

import numpy as np
import pandas as pd

from snowcast import experiments as ex
from snowcast import probe_models
from snowcast.features import FEATURES_EXTRA, MM_FEATURES, MM_SHORT, add_features, add_multimodel
from tests.test_model import _synthetic_table


def _with_mm(table: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    t = table.copy()
    t["mm_mean"] = np.log1p(t["fc_snow"]) + rng.normal(0, 0.1, len(t))
    t["mm_spread"] = rng.random(len(t))
    t["mm_agree"] = (t["fc_snow"] > 0.5).astype(float)
    t["mm_max"] = t["mm_mean"] + 0.1
    return t


def test_interaction_features_flag_wet_cold_days():
    t = pd.DataFrame({"prior": [0.3, 0.3], "fc_snow": [0.0, 0.0], "fc_precip": [2.0, 2.0],
                      "fc_tmin": [-5.0, 2.0], "fc_tmax": [-1.0, 9.0], "lead": [2, 2]})
    out = add_features(t)
    assert out["x_wetcold"].tolist() == [1.0, 0.0]
    assert out["x_marginal"].tolist() == [0.0, 0.0]
    assert out.loc[0, "x_precip_cold"] > 0 and out.loc[1, "x_precip_cold"] == 0
    assert set(FEATURES_EXTRA) <= set(out.columns)


def test_multimodel_features_agreement_spread_and_minimum_members():
    t = pd.DataFrame({"station": "K", "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
                      "lead": 3, "fc_snow": [2.0, 1.0]})
    mm = pd.DataFrame({"station": "K", "date": pd.to_datetime(["2025-01-01", "2025-01-02"]), "lead": 3})
    for i, m in enumerate(MM_SHORT):
        mm[f"snow_{m}"] = [2.0 if i < 2 else 0.0, np.nan]  # day 2: only the best-match member exists
    out = add_multimodel(t, mm)
    assert abs(out.loc[0, "mm_agree"] - 3 / 5) < 1e-9  # best + 2 of 4 models forecast snow
    assert out.loc[0, "mm_spread"] > 0
    assert out.loc[1, MM_FEATURES].isna().all()  # <3 members: no features, row will be excluded


def test_variants_score_identical_rows_and_compare():
    results = ex.run_variants(_synthetic_table())
    assert list(results) == [ex.BASE, "B_logit_interactions", "C_logit_station_effects",
                             "D_boosting_challenger"]
    out = ex.compare(results)
    assert out.loc[0, "verdict_vs_A"] == "(reference)" and out.loc[0, "vs_A"] == 0
    assert out.loc[3, "builds_on"] == "C_logit_station_effects"
    assert out["verdict_vs_A"].isin(["(reference)", "BETTER", "WORSE", "within noise"]).all()


def test_multimodel_variants_appear_only_when_features_exist():
    results = ex.run_variants(_with_mm(_synthetic_table()))
    assert {"E_logit_multimodel", "F_boosting_multimodel"} <= set(results)
    out = ex.compare(results).set_index("variant")
    assert out.loc["E_logit_multimodel", "builds_on"] == "C_logit_station_effects"
    assert out.loc["F_boosting_multimodel", "builds_on"] == "E_logit_multimodel"
    assert ex.skill_by_season(results).shape[0] == 6
    assert ex.skill_by_lead(results).shape[0] == 6
    assert ex.best_variant(ex.compare(results)) in results


def test_reliability_accounts_for_every_row_and_plots(tmp_path):
    bt = ex.run_variants(_synthetic_table())[ex.BASE]
    rel = ex.reliability(bt)
    assert rel["n"].sum() == len(bt) and 0 <= ex.calibration_error(rel) <= 1
    ex.plot_reliability(bt, tmp_path / "r.png")
    assert (tmp_path / "r.png").stat().st_size > 1000


def test_bootstrap_detects_a_clearly_worse_variant():
    results = ex.run_variants(_synthetic_table())
    ruined = results[ex.BASE].copy()
    ruined["p_model"] = np.clip(1 - ruined["p_model"], 0, 1)  # predictions turned upside down
    results["Z_ruined"] = ruined
    out = ex.compare(results).set_index("variant")
    assert out.loc["Z_ruined", "verdict_vs_A"] == "WORSE"


def test_probe_parses_filled_and_error_responses():
    class R:
        def __init__(self, code, body):
            self.status_code, self._b, self.text = code, body, str(body)
        def json(self):
            return self._b
    ok = R(200, {"hourly": {"snowfall_previous_day1": [0.0, None], "precipitation_previous_day1": [1, 2],
                            "temperature_2m_previous_day1": [None, None]}})
    res = probe_models.probe("m", "2024-12-01", "2024-12-14", get=lambda *a, **k: ok)
    assert res["snowfall"] == 0.5 and res["precipitation"] == 1.0 and res["temperature_2m"] == 0.0
    bad = probe_models.probe("m", "a", "b", get=lambda *a, **k: R(400, {"reason": "bad model"}))
    assert bad["status"].startswith("HTTP 400")


def test_champion_steps_back_to_simpler_variant_on_a_tie():
    base = {"skill": 0.0, "builds_on": None, "verdict_vs_that": None}
    rows = [
        {**base, "variant": "A_logit", "verdict_vs_A": "(reference)"},
        {**base, "variant": "C_logit_station_effects", "verdict_vs_A": "BETTER", "skill": 0.27,
         "builds_on": "B_logit_interactions", "verdict_vs_that": "BETTER"},
        {**base, "variant": "E_logit_multimodel", "verdict_vs_A": "BETTER", "skill": 0.40,
         "builds_on": "C_logit_station_effects", "verdict_vs_that": "BETTER"},
        {**base, "variant": "F_boosting_multimodel", "verdict_vs_A": "BETTER", "skill": 0.403,
         "builds_on": "E_logit_multimodel", "verdict_vs_that": "within noise"},
    ]
    assert ex.best_variant(pd.DataFrame(rows)) == "E_logit_multimodel"
    rows[3]["verdict_vs_that"] = "BETTER"
    assert ex.best_variant(pd.DataFrame(rows)) == "F_boosting_multimodel"

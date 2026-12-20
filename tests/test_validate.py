import pandas as pd

from snowcast import validate as v

CODES = ["KMSP", "KNYC"]


def _preds(**over):
    rows = [dict(run_at_utc="2026-12-22T12:00:00+00:00", run_date="2026-12-22", target_date="2026-12-25",
                 station=c, lead=3, source="model_v2", p_snow=0.3, climatology=0.2) for c in CODES]
    df = pd.DataFrame(rows)
    for k, val in over.items():
        df.loc[0, k] = val
    return df


def levels(problems):
    return [lvl for lvl, _ in problems]


def test_clean_predictions_pass():
    assert v.check_predictions(_preds(), CODES) == []


def test_probability_outside_zero_one_is_an_error():
    assert "ERROR" in levels(v.check_predictions(_preds(p_snow=1.4), CODES))
    assert "ERROR" in levels(v.check_predictions(_preds(p_snow=float("nan")), CODES))


def test_unknown_station_missing_station_and_bad_source_are_errors():
    assert "unknown stations" in str(v.check_predictions(_preds(station="KXXX"), CODES))
    assert "missing" in str(v.check_predictions(_preds().iloc[:1], CODES))
    assert "unexpected source" in str(v.check_predictions(_preds(source="mystery"), CODES))


def test_base_rate_fallback_is_only_a_warning():
    out = v.check_predictions(_preds(source="climatology_fallback"), CODES)
    assert levels(out) == ["WARNING"]


def test_kalshi_checks():
    k = pd.DataFrame([dict(fetched_at="t", code="KMSP", yes_bid=0.5, yes_ask=0.4, market_prob=0.45),
                      dict(fetched_at="t", code="KNYC", yes_bid=0.1, yes_ask=0.2, market_prob=1.5)])
    out = v.check_kalshi(k, CODES)
    assert "ERROR" in levels(out) and "WARNING" in levels(out)
    assert v.check_kalshi(k.iloc[:1].assign(yes_bid=0.3, yes_ask=0.4), ["KMSP"]) == []

import pandas as pd
import pytest
import requests

from snowcast.ingest import kalshi


class _Resp:
    def __init__(self, status, markets=None, headers=None):
        self.status_code, self._markets, self.headers = status, markets or [], headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} Client Error")

    def json(self):
        return {"markets": self._markets}


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(kalshi.time, "sleep", lambda s: None)
    monkeypatch.setattr(kalshi, "PAUSE", 0)


def test_429_is_retried_then_succeeds(monkeypatch):
    answers = iter([_Resp(429), _Resp(429, headers={"Retry-After": "1"}), _Resp(200, [{"ticker": "a"}])])
    monkeypatch.setattr(kalshi.requests, "get", lambda *a, **k: next(answers))
    assert kalshi.fetch_series("X") == [{"ticker": "a"}]


def test_gives_up_with_an_error_after_the_last_attempt(monkeypatch):
    monkeypatch.setattr(kalshi.requests, "get", lambda *a, **k: _Resp(429))
    with pytest.raises(requests.exceptions.HTTPError):
        kalshi.fetch_series("X")


def test_one_bad_series_does_not_lose_the_others(monkeypatch):
    def fake(series):
        if series.endswith("BOS"):
            raise requests.exceptions.HTTPError("429")
        return [{"ticker": series, "yes_bid": 40, "yes_ask": 50, "status": "active"}]
    monkeypatch.setattr(kalshi, "fetch_series", fake)
    df, failed = kalshi.snapshot()
    assert len(failed) == 1 and failed[0].endswith("BOS")
    assert len(df) >= 1 and df["market_prob"].between(0, 1).all()


def test_main_writes_partial_prices_and_fails_only_when_nothing_came_back(monkeypatch, tmp_path):
    monkeypatch.setattr(kalshi, "RAW", tmp_path)
    row = dict(fetched_at="t", code="KBOS", ticker="a", status="active",
               yes_bid=0.4, yes_ask=0.5, market_prob=0.45)
    monkeypatch.setattr(kalshi, "snapshot", lambda: (pd.DataFrame([row]), ["KXSNOWXMASNYC"]))
    assert kalshi.main() == 0 and (tmp_path / "kalshi_prices.csv").exists()
    monkeypatch.setattr(kalshi, "snapshot", lambda: (pd.DataFrame(), ["a", "b"]))
    assert kalshi.main() == 1

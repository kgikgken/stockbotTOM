"""地合いスコア: VIX と米10年金利は水準で見る（2026-12-17 の修正）。"""
import numpy as np
import pandas as pd

from stockbot import market, screen


def _patch(monkeypatch, us=0.0, vix=20.0, tnx=4.5):
    vals = {"DIA": (1, us), "QQQ": (1, us), "IWM": (1, us), "SOXX": (1, us),
            "^VIX": (vix, 3.0), "^TNX": (tnx, 1.0)}
    monkeypatch.setattr(market, "fetch_last_and_change", lambda t, period="5d": vals[t])


def test_neutral_day(monkeypatch):
    _patch(monkeypatch)
    m = market.calc_market_summary()
    assert (m["score"], m["regime"]) == (50, "neutral")
    assert m["vix"] == 20.0 and m["y10"] == 4.5


def test_vix_level_and_yield_level(monkeypatch):
    _patch(monkeypatch, vix=14.0, tnx=3.8)
    assert market.calc_market_summary()["score"] == 65          # +10 +5
    _patch(monkeypatch, vix=30.0, tnx=5.2, us=-1.0)
    m = market.calc_market_summary()
    assert m["score"] == 50 - 5 - 20 - 5 and m["regime"] == "risk_off"


def test_old_tenfold_tnx_quote():
    assert market.ten_year_yield(42.0) == 4.2
    assert market.ten_year_yield(4.2) == 4.2
    assert np.isnan(market.ten_year_yield(np.nan))


def test_missing_data_does_not_crash(monkeypatch):
    monkeypatch.setattr(market, "fetch_last_and_change", lambda t, period="5d": (np.nan, np.nan))
    m = market.calc_market_summary()
    assert m["score"] == 50 and m["vix"] is None and m["us_avg"] is None


def test_earnings_window():
    idx = pd.bdate_range(end="2026-12-17", periods=5)
    df = pd.DataFrame({"Close": 1.0}, index=idx)
    e = pd.DataFrame({"ticker": ["1111.T", "1111.T", "2222.T"],
                      "earnings_date": [pd.Timestamp("2026-11-01").date(), pd.Timestamp("2026-12-20").date(),
                                        pd.Timestamp("2026-12-21").date()]})
    assert not screen.passes_event_risk("1111.T", df, e)    # 3日後
    assert screen.passes_event_risk("2222.T", df, e)        # 4日後
    assert screen.passes_event_risk("3333.T", df, e)        # 予定なし
    assert screen.passes_event_risk("1111.T", df, e.iloc[0:0])

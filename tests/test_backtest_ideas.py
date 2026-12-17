"""思いつく限りの確かめ（stockbot/backtest_ideas.py）: 配当利回り・大型株の選び方・業種の乗り換え・買う時期。"""
import numpy as np
import pandas as pd

from stockbot import backtest_ideas as bi
from test_backtest_factors import _hist


def _extra(h):
    d = h["dates"]
    n = len(d)
    # 配当: 1004.T は毎年 50円（高配当）、1005.T は 10円、それ以外は無し
    div_t, div_d, div_a = [], [], []
    for t, amt in (("1004.T", 50.0), ("1005.T", 10.0)):
        for y in (2017, 2018):
            div_t.append(t)
            div_d.append(np.datetime64(f"{y}-03-29"))
            div_a.append(amt)
    # 業種 ETF 3本: 1617.T は上がり続け、1618.T は横ばい、1619.T は下がり続ける
    s_c = np.column_stack([1000 * np.exp(np.cumsum(np.full(n, g))) for g in (0.002, 0.0, -0.002)])
    return {"div_ok": h["tickers"][:-1], "div_tickers": div_t, "div_dates": np.array(div_d, dtype="datetime64[D]"),
            "div_amounts": np.array(div_a), "s_dates": d, "s_tickers": ["1617.T", "1618.T", "1619.T"],
            "s_O": s_c.copy(), "s_C": s_c}


def test_dividend_yield():
    d = np.array(["2017-03-29", "2018-03-29"], dtype="datetime64[D]")
    a = np.array([30.0, 40.0])
    assert bi.dividend_yield(d, a, np.datetime64("2018-06-01"), 1000.0) == 4.0     # 1年以内は 2018-03 の分だけ
    assert bi.dividend_yield(d, a, np.datetime64("2018-03-28"), 1000.0) == 3.0


def test_run_picks_sectors_timing_and_dividends(monkeypatch):
    monkeypatch.setattr(bi, "LAST_SELL", "2018-06-29")
    monkeypatch.setattr(bi, "MIN_AVG_TURNOVER", 0)
    monkeypatch.setattr(bi, "TOP_N", 3)
    monkeypatch.setattr(bi, "SECTOR_N", 1)
    h, uni = _hist()
    n = len(h["dates"])
    h["us_dates"] = h["dates"]
    h["us_tickers"] = ["DIA", "QQQ", "IWM", "SOXX", "^VIX", "^TNX"]
    h["us_close"] = np.column_stack([np.full(n, 100.0)] * 4 + [np.full(n, 14.0), np.full(n, 3.8)])   # 毎回 65点
    e = _extra(h)
    months, chosen = bi.run(h, e, uni, log=lambda m: None)
    assert months["buy"].iloc[0] == "2018-01-05"
    first = chosen[chosen["buy"] == "2018-01-05"]
    assert first[first["idea"] == "L_div"]["ticker"].tolist()[:2] == ["1004.T", "1005.T"]
    assert first[first["idea"] == "S_mom1"]["ticker"].tolist() == ["1617.T"]
    assert first[first["idea"] == "S_rev1"]["ticker"].tolist() == ["1619.T"]
    assert months["T_on_in"].all() and months["T_not_off_in"].all()                # 地合いは毎回「やや強め」
    assert months["T_ma200_in"].all()                                              # TOPIX は上がり続ける
    m0 = months.iloc[0]
    assert abs(m0["T_on"] - m0["topix"]) < 1e-12
    s = bi.summarize(months)
    assert set(bi.IDEAS) <= set(s["idea"]) and "pass" in s.columns


def test_switch_cost(monkeypatch):
    monkeypatch.setattr(bi, "LAST_SELL", "2018-06-29")
    monkeypatch.setattr(bi, "MIN_AVG_TURNOVER", 0)
    h, uni = _hist()
    n = len(h["dates"])
    h["us_dates"] = h["dates"]
    h["us_tickers"] = ["DIA", "QQQ", "IWM", "SOXX", "^VIX", "^TNX"]
    # 米国が1日おきに大きく上下 → 地合いが回ごとに変わる
    us = 100 * np.cumprod(np.where(np.arange(n) % 2 == 0, 1.05, 1 / 1.05))
    h["us_close"] = np.column_stack([us] * 4 + [np.full(n, 20.0), np.full(n, 4.5)])
    months, _ = bi.run(h, _extra(h), uni, log=lambda m: None)
    on = months["T_on_in"].tolist()
    for k in range(1, len(on)):
        want = (months["topix"].iloc[k] if on[k] else 0.0) - (bi.SWITCH_COST if on[k] != on[k - 1] else 0.0)
        assert abs(months["T_on"].iloc[k] - want) < 1e-12

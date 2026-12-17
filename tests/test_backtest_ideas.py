"""思いつく限りの確かめ（stockbot/backtest_ideas.py）: 配当利回り・配当込みの成績・大型株の選び方・業種の乗り換え・買う時期。"""
import numpy as np
import pandas as pd

from stockbot import backtest_ideas as bi
from test_backtest_factors import _hist

US = ["DIA", "QQQ", "IWM", "SOXX", "^VIX", "^TNX"]


def _extra(h):
    d = h["dates"]
    n = len(d)
    # 配当: 1004.T は毎年 50円（高配当）と、最初の回に持っている間の 30円。1005.T は 10円。1306.T・1617.T にも分配金
    div = [("1004.T", "2017-03-29", 50.0), ("1004.T", "2018-03-29", 50.0), ("1004.T", "2018-01-15", 30.0),
           ("1005.T", "2017-03-29", 10.0), ("1005.T", "2018-03-29", 10.0),
           ("1306.T", "2018-01-10", 20.0), ("1617.T", "2018-01-12", 5.0)]
    # 業種 ETF 3本: 1617.T は上がり続け、1618.T は横ばい、1619.T は下がり続ける
    s_c = np.column_stack([1000 * np.exp(np.cumsum(np.full(n, g))) for g in (0.002, 0.0, -0.002)])
    return {"div_ok": h["tickers"][:-1], "div_tickers": [x[0] for x in div],
            "div_dates": np.array([x[1] for x in div], dtype="datetime64[D]"), "div_amounts": np.array([x[2] for x in div]),
            "s_dates": d, "s_tickers": ["1617.T", "1618.T", "1619.T"], "s_O": s_c.copy(), "s_C": s_c}


def _setup(monkeypatch, us_close):
    monkeypatch.setattr(bi, "LAST_SELL", "2018-06-29")
    monkeypatch.setattr(bi, "MIN_AVG_TURNOVER", 0)
    monkeypatch.setattr(bi, "TOP_N", 3)
    monkeypatch.setattr(bi, "SECTOR_N", 1)
    h, uni = _hist()
    h["us_dates"] = h["dates"]
    h["us_tickers"] = US
    h["us_close"] = us_close(len(h["dates"]))
    return h, uni


def test_dividend_yield_and_paid():
    d = np.array(["2017-03-29", "2018-03-29"], dtype="datetime64[D]")
    a = np.array([30.0, 40.0])
    assert bi.dividend_yield(d, a, np.datetime64("2018-06-01"), 1000.0) == 4.0     # 1年以内は 2018-03 の分だけ
    assert bi.dividend_yield(d, a, np.datetime64("2018-03-28"), 1000.0) == 3.0
    divs = {"X": (d, a)}
    # 寄りで買った日が権利落ち日なら受け取れない。売る日が権利落ち日なら受け取れる
    assert bi.paid(divs, "X", np.datetime64("2018-03-29"), np.datetime64("2018-04-20")) == 0.0
    assert bi.paid(divs, "X", np.datetime64("2018-03-01"), np.datetime64("2018-03-29")) == 40.0
    assert bi.paid(divs, "Y", np.datetime64("2018-03-01"), np.datetime64("2018-03-29")) == 0.0


def test_run_picks_sectors_timing_and_dividends(monkeypatch):
    # 米国の値は毎回同じ → 地合いは毎回「やや強め」
    h, uni = _setup(monkeypatch, lambda n: np.column_stack([np.full(n, 100.0)] * 4 + [np.full(n, 14.0), np.full(n, 3.8)]))
    months, chosen = bi.run(h, _extra(h), uni, log=lambda m: None)
    assert months["buy"].iloc[0] == "2018-01-05"
    first = chosen[chosen["buy"] == "2018-01-05"]
    assert first[first["idea"] == "L_div"]["ticker"].tolist()[:2] == ["1004.T", "1005.T"]
    assert first[first["idea"] == "S_mom1"]["ticker"].tolist() == ["1617.T"]
    assert first[first["idea"] == "S_rev1"]["ticker"].tolist() == ["1619.T"]
    assert months["T_on_in"].all() and months["T_not_off_in"].all()
    assert months["T_ma200_in"].all()                                              # TOPIX は上がり続ける
    d = h["dates"]
    b = int(np.searchsorted(d, np.datetime64("2018-01-05")))
    # 配当込み: 持っている間に権利落ちした分を足す（株価だけの成績は変わらない）
    r = first[(first["idea"] == "L_div") & (first["ticker"] == "1004.T")].iloc[0]
    assert abs((r["tr"] - r["ret"]) - 30.0 / h["O"][b, 4] * 100) < 1e-9
    m0 = months.iloc[0]
    tx = h["tickers"].index(bi.TOPIX_ETF)
    assert abs((m0["topix_tr"] - m0["topix"]) - 20.0 / h["O"][b, tx] * 100) < 1e-9
    e = _extra(h)
    s = first[first["idea"] == "S_mom1"].iloc[0]
    assert abs((s["tr"] - s["ret"]) - 5.0 / e["s_O"][b, 0] * 100) < 1e-9
    assert abs(m0["T_on"] - m0["topix"]) < 1e-12 and abs(m0["T_on_tr"] - m0["topix_tr"]) < 1e-12
    # 参考の行（前回の4つを対象の全銘柄から）
    assert first[first["idea"] == "L_mom"]["ticker"].tolist() == ["1011.T", "1010.T", "1009.T"]
    for total in (False, True):
        out = bi.summarize(months, total)
        assert set(bi.IDEAS) | set(bi.REFS) <= set(out["idea"])
        assert out.loc[out["idea"].isin(bi.REFS), "pass"].isna().all()


def test_switch_cost(monkeypatch):
    def us(n):   # 米国が「上げ・上げ・下げ」をくり返す → 買う日（20営業日ごと）の前日の動きが回ごとに変わる
        x = 100 * np.cumprod(np.where(np.arange(n) % 3 == 2, 1 / 1.05, 1.05))
        return np.column_stack([x] * 4 + [np.full(n, 20.0), np.full(n, 4.5)])
    h, uni = _setup(monkeypatch, us)
    months, _ = bi.run(h, _extra(h), uni, log=lambda m: None)
    on = months["T_on_in"].tolist()
    assert any(on) and not all(on)                                                # 休む回と持つ回がある
    for k in range(1, len(on)):
        cost = bi.SWITCH_COST if on[k] != on[k - 1] else 0.0
        assert abs(months["T_on"].iloc[k] - ((months["topix"].iloc[k] if on[k] else 0.0) - cost)) < 1e-12
        assert abs(months["T_on_tr"].iloc[k] - ((months["topix_tr"].iloc[k] if on[k] else 0.0) - cost)) < 1e-12

"""確かめの3回目（stockbot/backtest_ideas2.py）: 数え方・月末月初の日・急騰の出来事・権利取りの出来事・向きの判定。"""
import numpy as np
import pandas as pd

from stockbot import backtest_ideas2 as b2

US = ["DIA", "QQQ", "IWM", "SOXX", "^VIX", "^TNX"]


def test_welch_and_nw():
    d, t = b2.welch([1, 2, 3, 4], [0, 1, 0, 1])
    assert abs(d - 2.0) < 1e-12 and t > 2
    x = np.array([1.0, -1.0] * 20) + 0.5
    assert abs(b2.nw_t(x, 0) - 0.5 / np.sqrt(np.var(x) / len(x))) < 1e-9
    assert b2.nw_t(x, 3) > b2.nw_t(x, 0)          # 交互に動く列は、ラグを入れると t が大きくなる
    assert b2.verdict(-1.0, -2.5, 2.0) == "逆向き" and b2.verdict(1.0, 2.5, 2.0) == "順向き"
    assert b2.verdict(-1.0, -1.5, 2.0) == "向きなし"


def test_tom_flags():
    d = pd.bdate_range("2019-01-01", "2019-03-31").values.astype("datetime64[D]")
    f = b2.tom_flags(d)
    jan = d.astype("datetime64[M]") == np.datetime64("2019-01")
    assert f[jan].sum() == 7 and f[jan][:3].all() and f[jan][-4:].all() and not f[jan][3:-4].any()


def _long(n_years=("2004-01-01", "2019-12-31")):
    idx = pd.bdate_range(*n_years)
    n = len(idx)
    c = 1000 * np.exp(np.cumsum(np.full(n, 0.0002)))
    h = {"dates": idx.values.astype("datetime64[D]"), "tickers": ["1306.T"]}
    for k in "OHLC":
        h[k] = c.reshape(-1, 1).copy()
    h["O"] = (c / 1.001).reshape(-1, 1)                         # 寄り→引けで毎日 +0.1%
    h["V"] = np.full((n, 1), 1e6)
    h["us_dates"] = h["dates"]
    h["us_tickers"] = US
    up = np.where(np.arange(n) % 2 == 0, 1.03, 1 / 1.03)       # 米国が1日おきに大きく上下
    us = 100 * np.cumprod(up)
    h["us_close"] = np.column_stack([us] * 4 + [np.full(n, 14.0), np.full(n, 3.8)])
    h["div_dates"] = np.array(["2010-07-08"], dtype="datetime64[D]")
    h["div_amounts"] = np.array([5.0])
    return h


def test_timing_parts_run(monkeypatch):
    monkeypatch.setattr(b2, "OLD", ("2006-01-01", "2007-12-31"))
    monkeypatch.setattr(b2, "NEW", ("2018-01-01", "2018-12-28"))
    monkeypatch.setattr(b2, "D_SPAN", ("2006-01-01", "2019-12-31"))
    L = _long()
    sa, ra = b2.part_a(L)
    a1 = [s for s in sa if s["test"] == "A1" and s["period"] == "2006-2017"][0]
    assert abs(a1["a"] - 0.1) < 1e-6 and abs(a1["b"] - 0.1) < 1e-6   # 寄り→引けは毎日同じ
    assert a1["n_a"] > 0 and a1["n_a"] < a1["n"]                      # 「やや強め」の日とそれ以外の日がある
    assert [s for s in sa if s["test"] == "A20" and s["period"] == "2006-2017"][0]["verdict"] in ("逆向き", "順向き", "向きなし")
    sb, rb = b2.part_b(L)
    assert sb[0]["n_a"] == sb[0]["n"]                                  # 上がり続けるので、いつも200日線より上
    sd, wd = b2.part_d(L)
    assert len(wd) > 100 and set(wd["days"]) <= {3, 4, 7}
    assert abs(sd[0]["diff"]) < 0.01                                   # 毎日同じ動きなので差はほぼ0（分配金の日だけ違う）


def _stocks():
    idx = pd.bdate_range("2017-06-01", "2018-09-28")
    n = len(idx)
    d = idx.values.astype("datetime64[D]")
    tickers, cols = [], {k: [] for k in "OHLCV"}
    ev = int(np.searchsorted(d, np.datetime64("2018-02-01")))
    # 1000.T: 2018-02-01 に +10%・出来高5倍。8営業日後にもう一度（数えない）
    c = np.full(n, 1000.0)
    c[ev:] *= 1.10
    c[ev + 8:] *= 1.08
    c[ev + 30:] *= 1.05
    v = np.full(n, 1e6)
    v[ev] = v[ev + 8] = 5e6
    # 1001.T: 権利取り用。2018-03-28 が権利落ち日、権利付き最終日まで少しずつ上がる
    c2 = 1000 * np.exp(np.cumsum(np.full(n, 0.0005)))
    for t, cc, vv in (("1000.T", c, v), ("1001.T", c2, np.full(n, 1e6))):
        tickers.append(t)
        for k, val in zip("OHLCV", (cc / 1.0, cc * 1.01, cc * 0.99, cc, vv)):
            cols[k].append(val)
    tickers.append("1306.T")
    tp = 1000 * np.exp(np.cumsum(np.full(n, 0.0002)))
    for k, val in zip("OHLCV", (tp, tp, tp, tp, np.full(n, 1e6))):
        cols[k].append(val)
    h = {k: np.column_stack(v) for k, v in cols.items()}
    h["dates"] = d
    h["tickers"] = tickers
    uni = pd.DataFrame({"ticker": tickers[:-1], "name": tickers[:-1], "sector": "機械"})
    e = {"div_ok": tickers, "div_tickers": ["1001.T", "1001.T", "1306.T"],
         "div_dates": np.array(["2017-09-27", "2018-03-28", "2018-02-05"], dtype="datetime64[D]"),
         "div_amounts": np.array([40.0, 40.0, 3.0])}
    return h, uni, e, ev


def test_part_c_events(monkeypatch):
    monkeypatch.setattr(b2, "MIN_AVG_TURNOVER", 0)
    monkeypatch.setattr(b2, "NEW", ("2018-01-01", "2018-09-28"))
    h, uni, e, ev = _stocks()
    out = b2.part_c(h, e, uni, log=lambda m: None)
    up = out[(out["kind"] == "up") & (out["ticker"] == "1000.T")]
    assert up["event"].tolist() == ["2018-02-01", "2018-02-01"]           # 8営業日後の2回目は数えない
    r20 = up[up["hold"] == 20].iloc[0]
    d = h["dates"]
    assert r20["buy"] == str(d[ev + 1]) and r20["sell"] == str(d[ev + 20])
    want = (h["C"][ev + 20, 0] / h["O"][ev + 1, 0] - 1) * 100
    assert abs(r20["ret"] - want) < 1e-9
    tp = ((h["C"][ev + 20, 2] + 3.0) / h["O"][ev + 1, 2] - 1) * 100       # TOPIX は分配金込み
    assert abs(r20["topix"] - tp) < 1e-9 and abs(r20["excess"] - (want - b2.COST - tp)) < 1e-9
    s = b2.summarize_c(out)
    assert {x["test"] for x in s} == {"C20_up", "C60_up", "C20_down", "C60_down"}


def test_part_e_events(monkeypatch):
    monkeypatch.setattr(b2, "MIN_AVG_TURNOVER", 0)
    monkeypatch.setattr(b2, "NEW", ("2018-01-01", "2018-09-28"))
    h, uni, e, _ = _stocks()
    out = b2.part_e(h, e, uni, log=lambda m: None)
    d = h["dates"]
    kx = int(np.searchsorted(d, np.datetime64("2018-03-28")))
    pre = out[out["kind"] == "pre"].iloc[0]
    assert pre["ticker"] == "1001.T" and pre["buy"] == str(d[kx - 20]) and pre["sell"] == str(d[kx - 1])
    assert pre["yield"] > 3.0                                               # 40円 ÷ 約1,100円
    thr = out[out["kind"] == "through"].iloc[0]
    want = ((h["C"][kx + 19, 1] + 40.0) / h["O"][kx - 20, 1] - 1) * 100       # 配当を受け取る
    assert thr["sell"] == str(d[kx + 19]) and abs(thr["ret"] - want) < 1e-9
    s = b2.summarize_e(out)
    assert [x["test"] for x in s] == ["E_pre", "E_through"]


def test_adjust_splits():
    d = pd.bdate_range("2014-12-15", periods=10).values.astype("datetime64[D]")
    c = np.array([100.0] * 5 + [10.2] * 5)                     # 1口→10口（その日に +2%）
    dd = np.array([d[2], d[7]])
    o, c2, da = b2.adjust_splits(d, c.copy(), c, dd, np.array([2.0, 0.3]), log=lambda m: None)
    assert np.allclose(c2[:5], 10.0) and np.allclose(c2[5:], 10.2) and np.allclose(da, [0.2, 0.3])
    _, c3, _ = b2.adjust_splits(d, c[::-1].copy(), c[::-1].copy(), dd, np.array([1.0, 1.0]), log=lambda m: None)
    assert np.allclose(c3[:5], 102.0)                           # 併合（10口→1口）も直す（10.2 × 10）
    odd = np.array([100.0] * 5 + [40.0] * 5)                    # 1/2.5 は分割の比にならない → そのまま
    _, c4, _ = b2.adjust_splits(d, odd.copy(), odd.copy(), dd, np.array([1.0, 1.0]), log=lambda m: None)
    assert np.allclose(c4, odd)


def test_drop_holidays_and_topix_series():
    d = pd.bdate_range("2017-12-27", "2018-01-12").values.astype("datetime64[D]")   # 2018-01-01〜03・08 は休業日
    n = len(d)
    h = {"dates": d, "tickers": ["1306.T"], "O": np.ones((n, 1)), "C": np.ones((n, 1)), "V": np.ones((n, 1)),
         "H": np.ones((n, 1)), "L": np.ones((n, 1))}
    out = b2.drop_holidays(h)
    gone = {"2018-01-01", "2018-01-02", "2018-01-03", "2018-01-08"}
    assert gone.isdisjoint(set(out["dates"].astype(str))) and len(out["dates"]) == n - 4 and out["C"].shape == (n - 4, 1)
    h["V"][1, 0] = 0                                            # 出来高0の行（2017-12-28）も外す
    h["div_dates"] = np.array([], dtype="datetime64[D]")
    h["div_amounts"] = np.array([])
    dd, _, _, _ = b2.topix_series(h, log=lambda m: None)
    assert "2017-12-28" not in set(dd.astype(str)) and gone.isdisjoint(set(dd.astype(str)))

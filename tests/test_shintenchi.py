"""shintenchi.py（相場の一生チェック）のテスト。合成データだけで動く（ネットワーク不要）。

python -m pytest tests/ で実行する。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import shintenchi as sh  # noqa: E402


# ------------------------------------------------------------ 合成データ
def frame(close, vol=None, spread=0.01, freq="B", end="2026-12-11", opens=None):
    close = np.asarray(close, dtype=float)
    n = len(close)
    idx = pd.date_range(end=end, periods=n, freq=freq)
    o = np.r_[close[0], close[:-1]] if opens is None else np.asarray(opens, dtype=float)
    hi = np.maximum(o, close) * (1 + spread / 2)
    lo = np.minimum(o, close) * (1 - spread / 2)
    v = np.full(n, 1_000_000.0) if vol is None else np.asarray(vol, dtype=float)
    return pd.DataFrame({"Open": o, "High": hi, "Low": lo, "Close": close, "Volume": v}, index=idx)


def weekly(close, vol=None, spread=0.03):
    return frame(close, vol, spread=spread, freq="W-FRI")


def wiggle(n, amp, period=7.0, seed=0):
    rng = np.random.default_rng(seed)
    return amp * np.sin(np.arange(n) * 2 * np.pi / period) + rng.normal(0, amp / 4, n)


def uptrend_daily(n=250, start=1000.0, rate=0.002, seed=1):
    return start * np.cumprod(1 + rate + wiggle(n, 0.004, seed=seed))


def append_to_ma25(close, rel_targets):
    """25日線に対して rel_targets（例 +0.006）の位置に終値を1本ずつ足す。"""
    c = list(close)
    for rel in rel_targets:
        ma = np.mean(c[-24:] + [c[-1]])  # 近似（新しい1本を入れる前の値で十分）
        c.append(ma * (1 + rel))
    return np.array(c)


# ------------------------------------------------------------ 週足: 長期高値ブレイク
def range_then_breakout(weeks_old=100, weeks_range=196, breakout_close=1050.0, vol_mult=2.0, old_peak=1250.0):
    old = np.linspace(old_peak, 950, weeks_old)             # 昔の高い時期 → 下げ
    rng = 900 + 80 * np.sin(np.arange(weeks_range) / 5.0)   # 820〜980 のレンジ
    rng[50] = 990                                           # レンジの上限（抜ける高値）
    last = np.array([985, 1000, 1030, breakout_close])
    close = np.r_[old, rng, last]
    vol = np.full(len(close), 1e6)
    vol[-4:] = 1e6 * vol_mult
    return weekly(close, vol)


def test_long_high_breakout_fires_on_range_break():
    w = range_then_breakout()
    r = sh.long_high_breakout(w)
    assert r is not None
    assert r["years"] > 3                      # 昔の高い時期以来
    assert r["level_months"] > 30              # レンジの上限は何年も抜けなかった
    assert r["vol_ok"]
    assert sh.analyze_weekly(w)["stage"] == "上昇初期"


def test_long_high_breakout_ignores_too_extended():
    # レンジの上限（990）から3割上まで一気に上げた: もう遅い
    w = range_then_breakout(breakout_close=1300.0, old_peak=1600.0)
    assert sh.long_high_breakout(w) is None


def test_long_high_breakout_ignores_plain_rally():
    # 毎週のように高値を更新しているだけ（抜けた高値が古くない）
    close = 1000 * np.cumprod(np.full(300, 1.006))
    assert sh.long_high_breakout(weekly(close)) is None


# ------------------------------------------------------------ 週足: 底練りからの放れ
def test_base_breakout_after_long_base_in_lower_half():
    decline = np.linspace(2000, 1000, 120)
    base = 1000 + 70 * np.sin(np.arange(120) / 6.0)          # 930〜1070 で2年以上
    last = np.array([1060, 1080, 1110, 1150])
    close = np.r_[decline, base, last]
    vol = np.full(len(close), 1e6)
    vol[-4:] = 2e6
    w = weekly(close, vol, spread=0.02)
    r = sh.base_breakout(w)
    assert r is not None
    assert r["weeks"] == 104
    assert r["vol_ok"]
    assert sh.analyze_weekly(w)["stage"] == "上昇初期"


def test_base_breakout_rejects_wide_range():
    decline = np.linspace(2000, 1000, 120)
    base = 1000 + 300 * np.sin(np.arange(120) / 6.0)         # 値幅が大きすぎる
    close = np.r_[decline, base, [1250, 1300, 1320, 1350]]
    assert sh.base_breakout(weekly(close, spread=0.02)) is None


# ------------------------------------------------------------ 週足: 局面
def test_stage_down():
    close = 2000 * np.cumprod(np.full(300, 0.995))
    assert sh.analyze_weekly(weekly(close))["stage"] == "下降"


def test_stage_up():
    close = 1000 * np.cumprod(1 + 0.004 + wiggle(300, 0.01, seed=3))
    assert sh.analyze_weekly(weekly(close))["stage"] in ("上昇中", "上昇初期")


def test_stage_top_after_big_runup_with_wild_swings():
    flat = 1000 + wiggle(200, 10, seed=4)
    rally = np.linspace(1000, 2300, 90)
    wild = 2200 + 180 * np.array([1, -1] * 5)
    close = np.r_[flat, rally, wild]
    w = weekly(close, spread=0.02)
    # 高値圏の足は値幅を大きくする
    w.loc[w.index[-10:], "High"] = w["Close"].iloc[-10:] * 1.09
    w.loc[w.index[-10:], "Low"] = w["Close"].iloc[-10:] * 0.91
    assert sh.analyze_weekly(w)["stage"] == "天井圏"


def test_top_stage_comes_before_a_fresh_breakout(monkeypatch):
    """大きく上げた後で値動きが荒い銘柄は、高値を抜けていても「上昇初期」にしない（2026-12-23 に順番を変えた）。"""
    flat = 1000 + wiggle(200, 10, seed=4)
    close = np.r_[flat, np.linspace(1000, 2300, 90), 2200 + 180 * np.array([1, -1] * 5)]
    w = weekly(close, spread=0.02)
    w.loc[w.index[-10:], "High"] = w["Close"].iloc[-10:] * 1.09
    w.loc[w.index[-10:], "Low"] = w["Close"].iloc[-10:] * 0.91
    lh = {"level": 2000.0, "years": 2.0, "level_months": 12.0, "beyond_history": True, "base_low": 1500.0,
          "vol_ratio": 1.0, "vol_ok": False}
    monkeypatch.setattr(sh.weekly, "long_high_breakout", lambda w: lh)
    got = sh.analyze_weekly(w)
    assert got["stage"] == "天井圏" and got["long_high"] == lh           # 抜けたこと自体は残す
    calm = weekly(np.r_[flat, np.linspace(1000, 1300, 100)], spread=0.02)
    assert sh.analyze_weekly(calm)["stage"] == "上昇初期"


def test_stage_bottoming():
    decline = np.linspace(3000, 1000, 150)
    base = 1000 + wiggle(150, 25, seed=5)
    assert sh.analyze_weekly(weekly(np.r_[decline, base], spread=0.02))["stage"] == "底練り"


def test_weekly_needs_enough_history():
    assert sh.analyze_weekly(weekly(np.linspace(100, 120, 30)))["stage"] == "不明"


# ------------------------------------------------------------ 日足: グランビル
def test_granville_2_dip_below_rising_ma25_and_back():
    c = uptrend_daily()
    c = append_to_ma25(c, [-0.004, -0.006, 0.006])
    sig = sh.granville(sh._daily_frame(frame(c)))
    assert "g2" in sig


def test_granville_3_bounce_on_rising_ma25():
    c = uptrend_daily()
    c = append_to_ma25(c, [0.03, 0.02, 0.012, 0.006, 0.004, 0.012])
    sig = sh.granville(sh._daily_frame(frame(c)))
    assert "g3" in sig and "g2" not in sig


def test_granville_needs_rising_ma25():
    c = 1500 * np.cumprod(1 - 0.002 + wiggle(250, 0.004, seed=2))   # 下げ相場
    c = append_to_ma25(c, [-0.004, -0.006, 0.006])
    sig = sh.granville(sh._daily_frame(frame(c)))
    assert "g2" not in sig and "g3" not in sig


def test_granville_1_turn_of_ma75():
    down = 1500 * np.cumprod(np.full(180, 0.997))          # 長い下げ
    bottom = down[-1]
    flat = bottom * (1 + wiggle(60, 0.002, seed=6))         # 底で横ばい（75日線が下げ止まる）
    below = np.full(18, bottom * 0.997)                     # 75日線のすぐ下
    c = np.r_[down, flat, below, bottom * 0.997, bottom * 1.025]   # 最後の日に上に抜ける
    d = sh._daily_frame(frame(c))
    m75 = d["ma75"].to_numpy()
    assert m75[-21] < m75[-41]                              # 前は下向きだった
    sig = sh.granville(d)
    assert "g1" in sig


# ------------------------------------------------------------ 日足: トレンドライン
def test_uptrend_line_touch():
    t = np.arange(240)
    base = 1000 * (1 + 0.0015 * t)
    c = base * (1 + 0.05 * np.sin(2 * np.pi * t / 30))
    d = sh._daily_frame(frame(c, spread=0.004))
    h, lo = d["High"].to_numpy()[-120:], d["Low"].to_numpy()[-120:]
    _, lows = sh.swing_points(h, lo, sh.SWING_K)
    (i1, p1), (i2, p2) = lows[-2], lows[-1]
    slope = (p2 - p1) / (i2 - i1)
    line_next = p2 + slope * (119 + 1 - i2)
    # 最後の足: 安値がラインに触れて陽線
    extra = pd.DataFrame(
        {"Open": [line_next * 1.002], "High": [line_next * 1.02], "Low": [line_next * 1.001],
         "Close": [line_next * 1.012], "Volume": [1e6]},
        index=[d.index[-1] + pd.offsets.BDay(1)],
    )
    raw = pd.concat([frame(c, spread=0.004), extra])
    sig = sh.trendlines(sh._daily_frame(raw))
    assert "tl" in sig


def test_downtrend_line_break_with_volume():
    t = np.arange(240)
    base = 1500 * (1 - 0.0012 * t)
    c = base * (1 + 0.04 * np.sin(2 * np.pi * t / 30))
    raw = frame(c, spread=0.004)
    d = sh._daily_frame(raw)
    h, lo = d["High"].to_numpy()[-120:], d["Low"].to_numpy()[-120:]
    highs, _ = sh.swing_points(h, lo, sh.SWING_K)
    (j1, q1), (j2, q2) = highs[-2], highs[-1]
    slope = (q2 - q1) / (j2 - j1)
    line_next = q2 + slope * (119 + 1 - j2)
    prev_close = float(raw["Close"].iloc[-1])
    assert prev_close < line_next
    extra = pd.DataFrame(
        {"Open": [prev_close], "High": [line_next * 1.03], "Low": [prev_close * 0.998],
         "Close": [line_next * 1.02], "Volume": [3e6]},
        index=[raw.index[-1] + pd.offsets.BDay(1)],
    )
    sig = sh.trendlines(sh._daily_frame(pd.concat([raw, extra])))
    assert "tl_break" in sig


# ------------------------------------------------------------ 日足: 底打ち
def test_selling_climax():
    flat = 1000 + wiggle(220, 5, seed=7)
    crash = np.linspace(1000, 720, 25)
    c = np.r_[flat, crash, [730]]
    raw = frame(c)
    i = raw.index[-1]
    raw.loc[i, ["Open", "High", "Low", "Close", "Volume"]] = [715, 735, 640, 730, 5e6]
    sig = sh.bottom_signals(sh._daily_frame(raw))
    assert "selling_climax" in sig


def test_island_bottom():
    flat = 1000 + wiggle(220, 5, seed=8)
    slide = np.linspace(1000, 850, 20)
    raw = frame(np.r_[flat, slide, [800, 795, 805, 860]], spread=0.004)
    ix = raw.index
    raw.loc[ix[-4], ["Open", "High", "Low", "Close"]] = [805, 810, 790, 800]   # 下に窓
    raw.loc[ix[-3], ["Open", "High", "Low", "Close"]] = [800, 808, 788, 795]
    raw.loc[ix[-2], ["Open", "High", "Low", "Close"]] = [796, 812, 790, 805]
    raw.loc[ix[-1], ["Open", "High", "Low", "Close"]] = [850, 868, 845, 860]   # 上に窓
    # 窓の前日の安値が島の高値より上になるように
    raw.loc[ix[-5], ["Low"]] = 840
    sig = sh.bottom_signals(sh._daily_frame(raw))
    assert "island_bottom" in sig


# ------------------------------------------------------------ 日足: 売り抜けの形
def test_failed_rally_below_high():
    up = np.linspace(800, 1500, 200)
    drop = np.linspace(1500, 1260, 15)
    rebound = np.linspace(1260, 1420, 20)
    fade = np.linspace(1420, 1360, 10)   # 戻り高値からも3%以上下げ始めた
    d = sh._daily_frame(frame(np.r_[up, drop, rebound, fade]))
    assert "戻りが高値を抜けない" in sh.danger_signals(d)


def test_gap_up_open_during_spike():
    base = 1000 + wiggle(230, 5, seed=9)
    spike = 1000 * np.cumprod(np.full(12, 1.025))
    c = np.r_[base, spike]
    opens = np.r_[c[0], c[:-1]]
    opens[-1] = c[-2] * 1.05   # 前日の高値より上で寄り付く
    d = sh._daily_frame(frame(c, opens=opens))
    assert "急騰中の窓開け寄り" in sh.danger_signals(d)


def test_quiet_uptrend_has_no_danger():
    d = sh._daily_frame(frame(uptrend_daily(seed=11)))
    found = sh.danger_signals(d)
    assert "急騰中の窓開け寄り" not in found
    assert "戻りが高値を抜けない" not in found
    assert "高値圏で値動きが荒い" not in found


# ------------------------------------------------------------ 全体
def test_screen_end_to_end_and_message():
    w = range_then_breakout()
    # 日足: 静かな上昇（週足のブレイクと合わせる）
    d = frame(uptrend_daily(seed=12, rate=0.001))
    daily = {
        "1111.T": ("テストA", "機械", d),
        "2222.T": ("テストB", "電気機器", frame(1500 * np.cumprod(np.full(250, 0.997)))),
    }
    weekly_map = {"1111.T": w, "2222.T": weekly(2000 * np.cumprod(np.full(300, 0.995)))}
    res = sh.screen(daily, weekly_map, log=lambda m: None)
    assert res["info"]["2222.T"]["stage"] == "下降"
    tickers = [r["ticker"] for r in res["candidates"]]
    assert "1111.T" in tickers and "2222.T" not in tickers
    top = res["candidates"][0]
    assert top["sl"] < top["buy_low"] <= top["buy_high"] < top["tp"]
    msg = sh.build_message(res)
    assert msg.startswith("◆ 相場の一生チェック（新天地流）")
    assert "1111.T テストA" in msg and "局面: 上昇初期" in msg
    assert "下降1" in msg
    line = sh.warning_line(res["info"]["2222.T"])
    assert "下降" in line and line.startswith("   ⚠ 新天地流")
    assert sh.warning_line(res["info"]["1111.T"]) == "" or "⚠" in sh.warning_line(res["info"]["1111.T"])


def test_fresh_break_is_not_dropped_for_wide_swings(monkeypatch):
    w = range_then_breakout()
    d = frame(uptrend_daily(seed=12, rate=0.001))
    monkeypatch.setattr(sh.daily, "danger_signals", lambda d, f=None, tl=None: ["高値圏で値動きが荒い"])
    rec = sh.evaluate("1111.T", "A", "機械", d, w)
    assert rec["candidate"] is not None              # 抜けたばかりなら外さない
    assert rec["dangers"] == ["高値圏で値動きが荒い"]   # 警告としては残す
    monkeypatch.setattr(sh.daily, "danger_signals", lambda d, f=None, tl=None: ["戻りが高値を抜けない"])
    assert sh.evaluate("1111.T", "A", "機械", d, w)["candidate"] is None


def test_stocks_that_already_ran_up_are_not_candidates():
    w = range_then_breakout()
    calm = frame(uptrend_daily(seed=12, rate=0.001))
    rec = sh.evaluate("1111.T", "A", "機械", calm, w)
    assert rec["candidate"] is not None and rec["too_high"] is False
    # 約半年（150営業日）の安値から 50% を超えて上げた
    c = np.r_[np.full(110, 1000.0) + wiggle(110, 4, seed=3), np.linspace(1000, 1560, 140)]
    rec = sh.evaluate("1111.T", "A", "機械", frame(c), w)
    assert rec["candidate"] is None and rec["too_high"] is True
    c = np.r_[np.full(110, 1000.0) + wiggle(110, 4, seed=3), np.linspace(1000, 1440, 140)]
    assert sh.evaluate("1111.T", "A", "機械", frame(c), w)["candidate"] is not None


def test_right_side_list_takes_only_the_right_side(monkeypatch):
    monkeypatch.setattr(sh.daily, "bottom_signals", lambda d: {"morning_star": {"low": 900.0}})
    monkeypatch.setattr(sh.daily, "danger_signals", lambda d, f=None, tl=None: [])
    d = frame(uptrend_daily(seed=12, rate=0.001))
    for stage, ok in (("下降", True), ("天井圏", True), ("上昇中", False), ("上昇初期", False), ("もみ合い", False), ("不明", False)):
        monkeypatch.setattr(sh.weekly, "analyze_weekly", lambda w, s=stage: {"ok": True, "stage": s, "tops": [], "bottoms": []})
        rec = sh.evaluate("1111.T", "A", "機械", d, None)
        assert (rec["bottom"] is not None) == ok and rec["not_right"] == (not ok), stage
    monkeypatch.setattr(sh.weekly, "analyze_weekly", lambda w: {"ok": True, "stage": "下降", "tops": [], "bottoms": []})
    text = sh.build_message(sh.screen({"1111.T": ("A", "機械", d)}, {}, log=lambda m: None))
    assert "1. 1111.T A（下降）: 明けの明星" in text
    monkeypatch.setattr(sh.weekly, "analyze_weekly", lambda w: {"ok": True, "stage": "もみ合い", "tops": [], "bottoms": []})
    res = sh.screen({"1111.T": ("A", "機械", d)}, {}, log=lambda m: None)
    assert res["bottoms"] == [] and res["n_not_right"] == 1 and res["n_too_high"] == 0


def test_build_message_on_error():
    msg = sh.build_message(None, "RuntimeError('boom')")
    assert "エラー" in msg and "影響なし" in msg


def test_fetch_weekly_splits_multiindex_and_retries():
    w = range_then_breakout()
    calls = []

    def fake(part):
        calls.append(list(part))
        if len(part) > 20:
            raise RuntimeError("too many")       # 大きい塊は失敗 → 小さい塊で取り直す
        cols = pd.MultiIndex.from_product([part, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]])
        data = {}
        for t in part:
            for f in ["Open", "High", "Low", "Close", "Volume"]:
                data[(t, f)] = w[f].to_numpy()
            data[(t, "Adj Close")] = w["Close"].to_numpy()
        return pd.DataFrame(data, index=w.index)[cols]

    tickers = [f"{1000 + i}.T" for i in range(30)]
    out = sh.fetch_weekly(tickers, chunk=100, pause=0, log=lambda m: None, downloader=fake)
    assert set(out) == set(tickers)
    assert len(calls) == 1 + 2                    # 30銘柄の失敗1回 + 20銘柄と10銘柄
    pd.testing.assert_series_equal(out["1000.T"]["Close"], w["Close"], check_names=False)


def test_weekly_placeholder_bar_is_dropped():
    w = range_then_breakout()
    extra = pd.DataFrame({"Open": [1050.0], "High": [1050.0], "Low": [1050.0], "Close": [1050.0], "Volume": [0.0]},
                         index=[w.index[-1] + pd.Timedelta(days=7)])
    assert sh.analyze_weekly(pd.concat([w, extra]))["stage"] == "上昇初期"

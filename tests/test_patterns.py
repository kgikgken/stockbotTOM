"""追加したパターン（ローソク足・チャートの形・週足・日足・地合い）のテスト。合成データだけで動く。"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shintenchi as sh  # noqa: E402
from shintenchi import candles as cd  # noqa: E402
from shintenchi import formations as fm  # noqa: E402
from test_shintenchi import frame, weekly, wiggle, uptrend_daily  # noqa: E402


def bars(rows):
    """[(o, h, l, c), ...] → 配列4本。"""
    a = np.array(rows, dtype=float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def ohlc_frame(rows, vol=None, freq="B", end="2026-12-11"):
    o, h, l, c = bars(rows)
    idx = pd.date_range(end=end, periods=len(c), freq=freq)
    v = np.full(len(c), 1e6) if vol is None else np.asarray(vol, float)
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx)


# ------------------------------------------------------------ ローソク足
def test_candles_top_patterns():
    o, h, l, c = bars([(100, 106, 99, 105), (106, 107, 98, 99)])
    assert cd.bearish_engulfing(o, h, l, c, 1, unit=4)
    o, h, l, c = bars([(100, 111, 99, 110), (105, 106, 104, 105.5)])
    assert cd.bearish_harami(o, h, l, c, 1, unit=8)
    o, h, l, c = bars([(100, 111, 99, 110), (111, 112, 110.5, 111.2), (110, 110.5, 102, 103)])
    assert cd.evening_star(o, h, l, c, 2, unit=8)
    o, h, l, c = bars([(100, 111, 99, 110), (111, 112, 103, 104)])
    assert cd.dark_cloud(o, h, l, c, 1, unit=8)
    o, h, l, c = bars([(100, 111, 99, 110), (112, 113, 109.8, 110.1)])
    assert cd.bearish_meeting(o, h, l, c, 1, unit=8)
    o, h, l, c = bars([(110, 110.5, 99, 100), (97, 99.4, 96.5, 99.1)])
    assert cd.on_neck(o, h, l, c, 1, unit=8)
    o, h, l, c = bars([(110, 110.5, 105, 106), (106, 106.5, 101, 102), (102, 102.5, 97, 98)])
    assert cd.three_black_crows(o, h, l, c, 2, unit=5)
    o, h, l, c = bars([(100, 110, 99, 109), (109, 110.2, 100, 101)])
    assert cd.tweezer_top(o, h, l, c, 1, 0.005)
    assert cd.one_mon_new_high(*bars([(100, 100.3, 98, 98.5)]), 0, prior_high=100.0)
    assert not cd.one_mon_new_high(*bars([(100, 103, 98, 98.5)]), 0, prior_high=100.0)


def test_candles_bottom_patterns():
    o, h, l, c = bars([(100, 101, 92, 93), (92, 93, 91, 92.5), (93, 99, 92.5, 98.5)])
    assert cd.morning_star(o, h, l, c, 2, unit=5)
    o, h, l, c = bars([(100, 105, 99.5, 104.5), (104.6, 109, 104.4, 108.5), (108.6, 113, 108.4, 112.5)])
    assert cd.red_three_soldiers(o, h, l, c, 2, unit=5)
    o, h, l, c = bars([(98, 100, 97, 99), (101, 104, 100.5, 103), (101.2, 104.5, 100.8, 103.8)])
    assert cd.gap_up_white_pair(o, h, l, c, 2)
    o, h, l, c = bars([(105, 105.5, 99, 100), (102, 107, 101.5, 106)])
    assert cd.bullish_tasuki(o, h, l, c, 1)


# ------------------------------------------------------------ チャートの形
def zigzag(points, steps=8):
    """節目の値を直線でつないだ終値の列。"""
    out = []
    for a, b in zip(points[:-1], points[1:]):
        out.extend(np.linspace(a, b, steps, endpoint=False))
    out.append(points[-1])
    return np.array(out)


def run_detect(c, vol=None, last_vol=None, spread=0.004):
    c = np.asarray(c, dtype=float)
    opens = np.r_[c[0], (c[:-1] + c[1:]) / 2.0]
    raw = frame(c, vol, spread=spread, opens=opens)
    if last_vol is not None:
        raw.loc[raw.index[-1], "Volume"] = last_vol
    d = sh.daily_frame(raw)
    return sh.daily.formations(d), d


def test_head_and_shoulders_neckline_break():
    pre = np.linspace(700, 900, 120)
    pattern = zigzag([900, 1000, 940, 1100, 945, 1005, 952], steps=10)
    f, _ = run_detect(np.r_[pre, pattern, [935]])
    assert "hs_top" in f


def test_double_bottom_neckline_up():
    pre = np.linspace(1300, 1000, 120)
    pattern = zigzag([1000, 900, 980, 902, 975], steps=10)
    f, _ = run_detect(np.r_[pre, pattern, [995]], last_vol=3e6)
    assert "double_bottom" in f


def test_rising_wedge_breakdown():
    pre = np.linspace(800, 1000, 120)
    pattern = zigzag([1000, 1100, 1040, 1160, 1120, 1200], steps=10)
    f, _ = run_detect(np.r_[pre, pattern, [1190, 1185, 1150]])
    assert "rising_wedge_down" in f


def test_ascending_triangle_breakout():
    pre = np.linspace(800, 950, 120)
    pattern = zigzag([950, 1100, 980, 1101, 1030, 1099, 1065, 1098], steps=10)
    f, _ = run_detect(np.r_[pre, pattern, [1125]], last_vol=3e6)
    assert "asc_triangle_up" in f


def test_broadening_at_highs():
    pre = np.linspace(700, 950, 120)
    pattern = zigzag([950, 1050, 980, 1080, 950, 1110, 1000], steps=10)
    f, _ = run_detect(np.r_[pre, pattern])
    assert "broadening" in f


def test_channel_top_parallel_line():
    h = np.array([10, 12, 11, 13, 12, 14], dtype=float)
    lows = [(0, 9.0), (2, 10.0)]
    highs = [(1, 12.0), (3, 13.0), (5, 14.0)]
    top = fm.channel_top(h, lows, highs, 6)
    # 谷の線は 1日0.5上がる。山の13（3日目）が線から一番離れる（13-10.5=2.5）
    assert abs(top - (9 + 0.5 * 6 + 2.5)) < 1e-9


# ------------------------------------------------------------ 週足
def test_breakout_retest_holds_old_high():
    old = np.linspace(1250, 950, 100)
    rng = 900 + 80 * np.sin(np.arange(180) / 5.0)
    rng[50] = 990
    run = np.array([1000, 1040, 1080, 1120, 1150, 1130, 1100, 1060, 1040, 1035])
    close = np.r_[old, rng, run]
    vol = np.full(len(close), 1e6)
    w = weekly(close, vol, spread=0.02)
    r = sh.breakout_retest(w)
    assert r is not None and r["level"] < 1060
    assert sh.analyze_weekly(w)["stage"] == "上昇初期"


def test_saucer_with_platform():
    lead = np.linspace(800, 1000, 60)
    t = np.linspace(0, np.pi, 70)
    cup = 1000 - 300 * np.sin(t)                     # 1000 → 700 → 1000 の丸い底
    platform = 960 + 15 * np.sin(np.arange(6))       # 縁の少し下で小さく保ち合い
    brk = np.array([990, 1010, 1030, 1055])
    close = np.r_[lead, cup, platform, brk]
    vol = np.full(len(close), 1e6)
    vol[-4:] = 2.5e6
    w = weekly(close, vol, spread=0.02)
    s = sh.saucer_breakout(w)
    assert s is not None and s["platform"] is not None
    assert s["vol_ok"]


def test_v_shaped_bottom_is_not_a_saucer():
    lead = np.linspace(800, 1000, 60)
    v_shape = np.r_[np.linspace(1000, 700, 35), np.linspace(700, 1000, 35)]   # 急な V 字
    platform = 960 + 15 * np.sin(np.arange(6))
    brk = np.array([990, 1010, 1030, 1055])
    close = np.r_[lead, v_shape, platform, brk]
    assert sh.saucer_breakout(weekly(close, spread=0.02)) is None


def test_weekly_candles_red_soldiers_at_lows_and_engulfing_at_highs():
    down = np.linspace(2000, 1000, 80)
    rows = [(x * 1.01, x * 1.02, x * 0.98, x) for x in down]
    rows += [(1000, 1042, 995, 1040), (1041, 1085, 1036, 1080), (1081, 1125, 1076, 1120)]
    w = ohlc_frame(rows, freq="W-FRI")
    assert "週足の赤三兵（安値圏）" in sh.weekly_candles(w)["bottoms"]
    up = np.linspace(1000, 2000, 80)
    rows = [(x * 0.99, x * 1.01, x * 0.98, x) for x in up]
    rows += [(2000, 2080, 1995, 2075), (2085, 2090, 1960, 1965)]
    w = ohlc_frame(rows, freq="W-FRI")
    assert "週足の陰の包み足" in sh.weekly_candles(w)["tops"]


# ------------------------------------------------------------ 日足
def test_granville_50day_bounce():
    c = uptrend_daily(n=250, rate=0.0015, seed=21)
    d = sh.daily_frame(frame(c))
    m50 = d["ma50"].to_numpy()
    # 25日線は割り込み、50日線の少し上で踏みとどまって反発
    tail = [m50[-1] * x for x in (1.035, 1.025, 1.016, 1.01, 1.008, 1.013)]
    c2 = np.r_[c, tail]
    d2 = sh.daily_frame(frame(c2))
    g = sh.granville(d2)
    assert d2["Close"].iloc[-1] < d2["ma25"].iloc[-1] or "g3" not in g
    assert "g3_50" in g


def test_bb_squeeze_breakout():
    rng = np.random.default_rng(5)
    wide = 1000 * np.cumprod(1 + rng.normal(0, 0.02, 160))
    quiet = wide[-1] * (1 + rng.normal(0, 0.002, 60))
    c = np.r_[wide, quiet, quiet[-1] * 1.05]
    vol = np.full(len(c), 1e6)
    vol[-1] = 3e6
    d = sh.daily_frame(frame(c, vol, spread=0.004))
    assert sh.bb_squeeze_breakout(d) is not None


def test_dormant_ignition():
    c = np.r_[1000 + wiggle(239, 3, seed=8), [1030]]
    vol = np.r_[np.full(160, 1e6), np.full(79, 3e5), [2e6]]
    d = sh.daily_frame(frame(c, vol))
    r = sh.dormant_ignition(d)
    assert r is not None and r["vol_mult"] >= 4


def test_news_gap_then_bearish_at_highs():
    c = uptrend_daily(n=240, rate=0.002, seed=31)
    raw = frame(c)
    last = raw.index[-1]
    prev_c = float(raw["Close"].iloc[-2])
    hi = float(raw["High"].max())
    raw.loc[last, ["Open", "High", "Low", "Close", "Volume"]] = [prev_c * 1.04, max(hi, prev_c * 1.045), prev_c * 1.0, prev_c * 1.01, 4e6]
    d = sh.daily_frame(raw)
    assert "高値圏で高く始まって陰線（材料出尽くし）" in sh.danger_signals(d)


def test_parabola_and_crash_day_low():
    base = 1000 + wiggle(220, 4, seed=41)
    para = 1000 * np.cumprod(np.r_[np.full(10, 1.012), np.full(10, 1.03)])
    d = sh.daily_frame(frame(np.r_[base, para]))
    assert "放物線の急騰（急落もしやすい）" in sh.danger_signals(d)

    base = uptrend_daily(n=230, rate=0.001, seed=42)
    c = list(base)
    c.append(c[-1] * 0.93)            # 急落した日
    c.extend([c[-1] * 1.01, c[-1] * 1.02, c[-1] * 1.0])
    raw = frame(np.array(c))
    crash_low = float(raw["Low"].iloc[-4])
    raw.loc[raw.index[-1], ["Open", "High", "Low", "Close"]] = [crash_low * 1.01, crash_low * 1.012, crash_low * 0.98, crash_low * 0.985]
    d = sh.daily_frame(raw)
    assert "急落した日の安値を割り込んだ" in sh.danger_signals(d)


def test_uptrend_line_break_is_a_warning():
    t = np.arange(240)
    c = 1000 * (1 + 0.0015 * t) * (1 + 0.05 * np.sin(2 * np.pi * t / 30))
    raw = frame(c, spread=0.004)
    d = sh.daily_frame(raw)
    h, lo = d["High"].to_numpy()[-120:], d["Low"].to_numpy()[-120:]
    _, lows = sh.swing_points(h, lo, sh.SWING_K)
    p, q = lows[-2], lows[-1]
    line_next = fm.line_at(p, q, 120)
    prev_c = float(raw["Close"].iloc[-1])
    if prev_c < line_next:      # 前日がもう線の下なら、この合成データでは調べられない
        return
    extra = pd.DataFrame({"Open": [prev_c], "High": [prev_c * 1.001], "Low": [line_next * 0.95],
                          "Close": [line_next * 0.96], "Volume": [1e6]},
                         index=[raw.index[-1] + pd.offsets.BDay(1)])
    d2 = sh.daily_frame(pd.concat([raw, extra]))
    tl = sh.trendlines(d2)
    assert "tl_broken" in tl
    assert "上昇トレンドラインを割った" in sh.danger_signals(d2, {}, tl)


def test_bottoms_tasuki_and_big_bull():
    base = uptrend_daily(n=230, rate=0.001, seed=51)
    c = list(base) + list(base[-1] * np.cumprod(np.full(8, 0.975)))
    raw = frame(np.array(c))
    p = float(raw["Close"].iloc[-1])
    extra = pd.DataFrame({"Open": [p * 1.0, p * 0.975], "High": [p * 1.002, p * 1.03],
                          "Low": [p * 0.968, p * 0.97], "Close": [p * 0.97, p * 1.02],
                          "Volume": [1e6, 3e6]},
                         index=[raw.index[-1] + pd.offsets.BDay(1), raw.index[-1] + pd.offsets.BDay(2)])
    d = sh.daily_frame(pd.concat([raw, extra]))
    assert "tasuki" in sh.bottom_signals(d)

    down = 2000 * np.cumprod(np.full(240, 0.996))
    raw = frame(down)
    p = float(raw["Close"].iloc[-1])
    atr = float(sh.daily_frame(raw)["atr20"].iloc[-1])
    raw.loc[raw.index[-1], ["Open", "High", "Low", "Close", "Volume"]] = [p, p + 3 * atr, p * 0.995, p + 2.8 * atr, 5e6]
    d = sh.daily_frame(raw)
    assert "big_bull" in sh.bottom_signals(d)


# ------------------------------------------------------------ 地合い
def universe_frames(n_tickers=300, n_days=230, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n_tickers):
        c = 1000 * np.cumprod(1 + drift + rng.normal(0, 0.015, n_days))
        out[f"{1000 + i}.T"] = frame(c, spread=0.01)
    return out


def test_breadth_counts_and_ratio():
    col = sh.BreadthCollector()
    frames = universe_frames()
    for t, df in frames.items():
        col.add(t, df)
    b = sh.compute_breadth(col)
    assert b["ok"] and b["issues"] == 300
    assert 60 < b["ad_ratio25"] < 160
    assert b["adv"] + b["dec"] <= 300
    lines = sh.breadth.lines(b)
    assert lines[0].startswith("騰落レシオ(25日)")


def test_hindenburg_lights_when_split_market():
    col = sh.BreadthCollector()
    rng = np.random.default_rng(1)
    n_days = 250            # 年初来（2026年1月から）をまかなう長さ
    for i in range(300):
        c = 1000 * np.cumprod(1 + rng.normal(0, 0.01, n_days))
        if i < 15:      # 新高値
            c[-1] = c.max() * 1.05
        elif i < 30:    # 新安値
            c[-1] = c.min() * 0.95
        else:           # 残りは最後の数日下げる（マクレランを負にする）
            c[-10:] = c[-11] * np.cumprod(np.full(10, 0.99))
        col.add(f"{2000 + i}.T", frame(c, spread=0.0))
    topix = frame(1000 * np.cumprod(np.full(120, 1.002)))
    b = sh.compute_breadth(col, fetch=lambda t: topix if t == "1306.T" else None)
    assert b["new_highs"] >= 7 and b["new_lows"] >= 7
    assert b["hindenburg"]
    assert any("ヒンデンブルグ・オーメン点灯" in x for x in sh.breadth.lines(b))


def test_breadth_highs_lows_from_long_daily_and_latest_date():
    """騰落は4か月分の日足、新高値・新安値は1年分の日足から。古い銘柄が混じっても最新の日を基準日にする。"""
    col = sh.BreadthCollector()
    rng = np.random.default_rng(3)
    for i in range(300):
        c = 1000 * np.cumprod(1 + rng.normal(0, 0.01, 250))
        if i < 20:
            c[-1] = c.max() * 1.03          # 1年の高値を更新
        long_df = frame(c, spread=0.0)
        short_df = long_df.tail(82)
        if i >= 170:                         # 4割強の銘柄は1週間古いデータのまま
            short_df = short_df.iloc[:-5]
        col.add(f"{3000 + i}.T", short_df)
        col.add_long(f"{3000 + i}.T", long_df)
    b = sh.compute_breadth(col)
    assert b["date"] == frame(np.ones(250)).index[-1].normalize()
    assert b["issues"] == 170
    assert b["hl_issues"] == 300 and b["new_highs"] >= 20
    text = "\n".join(sh.breadth.lines(b))
    assert "年初来高値" in text and "（300銘柄）" in text
    assert "億円" in text or "兆円" in text


def test_breadth_hides_highs_lows_without_long_data():
    col = sh.BreadthCollector()
    for t, df in universe_frames().items():
        col.add(t, df.tail(82))
    b = sh.compute_breadth(col)
    assert b["ok"] and b["hl_issues"] == 0 and not b["hindenburg"]
    assert not any("年初来高値" in x for x in sh.breadth.lines(b))
    assert any("判定できず" in x for x in sh.breadth.lines(b))


def test_fetch_daily_batches_and_keeps_long_enough():
    long_df = frame(1000 + wiggle(250, 5, seed=4))
    short_df = long_df.tail(30)
    calls = []

    def fake(part):
        calls.append(list(part))
        parts = {t: (short_df if t == "9999.T" else long_df) for t in part}
        return pd.concat(parts, axis=1)

    out = sh.fetch_daily(["1111.T", "2222.T", "9999.T"], pause=0, log=lambda m: None, downloader=fake)
    assert set(out) == {"1111.T", "2222.T"}
    assert len(out["1111.T"]) == 250
    assert len(calls) == 1   # 何かしら返った銘柄は取り直さない


def test_message_is_cut_below_line_limit():
    from shintenchi import scan
    cand = {"ticker": "1111.T", "name": "長い名前" * 30, "sector": "機械", "stage": "上昇初期",
            "labels": ["ラベル" * 40], "notes": ["メモ" * 40], "buy_low": 100.0, "buy_high": 101.0,
            "price": 101.0, "sl": 95.0, "tp": 120.0, "rr": 2.0}
    result = {"candidates": [cand] * 30, "n_candidates": 30, "bottoms": [], "stages": {}, "weekly_ok": True,
              "breadth": {}, "n_daily": 1}
    text = scan.build_message(result)
    assert len(text) <= 5000 and text.endswith("（長いので以下省略）")


def test_half_retrace_bounce():
    base = 1000 + wiggle(60, 3, seed=5)
    rise = np.linspace(1000, 1500, 60)          # 50%上げる
    pull = np.linspace(1500, 1255, 15)          # 上げ幅の半分（1250）近くまで押す
    c = np.r_[base, rise, pull, [1240, 1300]]   # 最後は陽線で前日の高値を超える
    opens = np.r_[c[0], c[:-1]]
    opens[-1] = 1245
    d = sh.daily_frame(frame(c, opens=opens))
    hr = sh.half_retrace(d)
    assert hr and abs(hr["half"] - 1250) < 15
    # 押しが浅い（3割）ときは出ない
    c2 = np.r_[base, rise, np.linspace(1500, 1360, 15), [1350, 1400]]
    opens2 = np.r_[c2[0], c2[:-1]]
    opens2[-1] = 1345
    assert sh.half_retrace(sh.daily_frame(frame(c2, opens=opens2))) is None

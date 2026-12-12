"""指示書（文書「新天地流の手法と再現チェック」の2章）の番号ごとのテスト。合成データだけで動く。

テスト名の頭の記号（B5b・S9 など）が指示書の番号。今回足した・変えた決まりを中心に確かめる。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shintenchi as sh  # noqa: E402
from shintenchi import breadth as br  # noqa: E402
from test_patterns import ohlc_frame, run_detect, zigzag  # noqa: E402
from test_shintenchi import frame, weekly, wiggle  # noqa: E402


# ------------------------------------------------------------ C3 移動平均線
def test_C3_daily_moving_averages_are_5_25_50():
    d = sh.daily_frame(frame(1000 + wiggle(200, 5, seed=1)))
    assert {"ma5", "ma25", "ma50"} <= set(d.columns)
    assert "ma75" not in d.columns


# ------------------------------------------------------------ B1 下値の切り上げ
def _range_breakout(lows_rising: bool):
    old = np.linspace(1250, 950, 100)
    rng = 900 + 80 * np.sin(np.arange(196) / 5.0)
    if lows_rising:
        rng = np.maximum(rng, 820 + 100 * np.linspace(0, 1, 196))   # 安値だけ切り上がる
    else:
        rng[-15] = 790                                              # 直近半年で安値を割った
    rng[50] = 990
    close = np.r_[old, rng, [985, 1000, 1030, 1050]]
    vol = np.full(len(close), 1e6)
    vol[-4:] = 2e6
    return weekly(close, vol)


def test_B1_higher_lows_flag():
    assert sh.long_high_breakout(_range_breakout(True))["higher_lows"]
    assert not sh.long_high_breakout(_range_breakout(False))["higher_lows"]


# ------------------------------------------------------------ B3 3年のレンジ
def test_B3_three_year_base():
    decline = np.linspace(2000, 1000, 110)
    base = 1000 + 60 * np.sin(np.arange(160) / 6.0)     # 940〜1060 で3年
    close = np.r_[decline, base, [1060, 1080, 1100, 1130]]
    r = sh.base_breakout(weekly(close, spread=0.02))
    assert r is not None and r["weeks"] == 156


# ------------------------------------------------------------ B5(b) 上昇三角形の下辺
def test_B5b_ascending_triangle_support_bounce():
    pre = np.linspace(800, 1000, 120)
    pattern = zigzag([1000, 1200, 1050, 1200, 1100, 1185, 1158], steps=10)
    f, _ = run_detect(np.r_[pre, pattern, [1165]])
    assert "asc_triangle_support" in f
    assert "asc_triangle_up" not in f


def test_B5a_still_fires_on_breakout():
    pre = np.linspace(800, 1000, 120)
    pattern = zigzag([1000, 1200, 1050, 1200, 1100, 1195], steps=10)
    f, _ = run_detect(np.r_[pre, pattern, [1230]], last_vol=3e6)
    assert "asc_triangle_up" in f


# ------------------------------------------------------------ B6・S9 週足のトレンドライン
def _weekly_uptrend(last):
    lead = 100 + wiggle(20, 0.5, seed=2)
    legs = zigzag([100, 130, 112, 150, 130, 165, 149], steps=6)
    return weekly(np.r_[lead, legs, last])


def test_B6_weekly_trendline_bounce():
    out = sh.trendline_w(_weekly_uptrend([152]))
    assert "tl_w" in out


def test_S9_weekly_trendline_break():
    out = sh.trendline_w(_weekly_uptrend([140]))
    assert "tl_w_broken" in out


# ------------------------------------------------------------ S9 上昇の中でいちばん大きな下げ
def _rise_then_drop(last_closes):
    base = 1000 + wiggle(120, 2, seed=3)
    legs = zigzag([1000, 1150, 1104, 1300, 1248, 1450, 1392, 1600], steps=10)
    fall = np.linspace(1600, 1495, 10)
    return np.r_[base, legs, fall, last_closes]


def test_S9_largest_pullback_fires_once():
    d = sh.daily_frame(frame(_rise_then_drop([1490, 1480])))
    assert "上昇の中でいちばん大きな下げ（天井の目印）" in sh.danger_signals(d)
    d_next = sh.daily_frame(frame(_rise_then_drop([1490, 1480, 1470])))
    assert "上昇の中でいちばん大きな下げ（天井の目印）" not in sh.danger_signals(d_next)   # 2日目は出さない


def test_S9_normal_pullback_is_quiet():
    d = sh.daily_frame(frame(_rise_then_drop([1550])))
    assert "上昇の中でいちばん大きな下げ（天井の目印）" not in sh.danger_signals(d)


# ------------------------------------------------------------ S10 ダイヤモンド・ラウンドトップ・ボリンジャー
def test_S10_diamond_breakdown():
    pre = np.linspace(800, 1000, 140)
    pattern = zigzag([960, 1040, 960, 1100, 900, 1050, 950], steps=10)
    tail = np.r_[np.linspace(955, 985, 6), [978, 960]]
    f, d = run_detect(np.r_[pre, pattern, tail])
    assert "diamond_down" in f
    assert "ダイヤモンド（高値圏）を下に抜けた" in sh.danger_signals(d, f)


def test_S10_round_top_weekly():
    pre = np.linspace(60, 100, 60)
    dome = 100 + 50 * np.sin(np.linspace(0, np.pi, 52))
    w = weekly(np.r_[pre, dome, [99, 97, 95, 93]])
    assert sh.round_top(w) is not None
    assert "週足のラウンドトップを下に抜けた" in sh.analyze_weekly(w)["tops"]


def test_S10_round_top_needs_round_shape():
    pre = np.linspace(60, 100, 60)
    spike = np.r_[np.linspace(100, 150, 26), np.linspace(150, 100, 26)]   # とがった天井
    assert sh.round_top(weekly(np.r_[pre, spike, [99, 97, 95, 93]])) is None


def test_S10_bollinger_squeeze_breaks_down_at_highs():
    trend = 1000 * np.cumprod(1 + 0.002 + wiggle(150, 0.01, seed=4))
    top = trend[-1]
    tight = top * (1 + wiggle(25, 0.002, seed=5))
    c = np.r_[trend, tight, top * 0.965]
    vol = np.full(len(c), 1e6)
    vol[-1] = 3e6
    d = sh.daily_frame(frame(c, vol, spread=0.004))
    assert "高値圏でボリンジャーの収束から下放れ" in sh.danger_signals(d)


# ------------------------------------------------------------ S11 月足・下放れ並び黒
def _monthly(rows, end="2026-11-01"):
    o, h, l, c = (np.array(x, float) for x in zip(*rows))
    idx = pd.date_range(end=end, periods=len(c), freq="MS")
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": 1e6}, index=idx)


def test_S11_monthly_tweezer_top():
    rise = [(p, p * 1.06, p * 0.97, p * 1.04) for p in np.linspace(1000, 2700, 46)]
    rows = rise + [(2800, 3500, 2750, 3400), (3400, 3505, 2900, 3000)]
    m = _monthly(rows)
    assert "月足の毛抜き天井" in sh.monthly_candles(m)["tops"]


def test_C2_monthly_uses_closed_months_only():
    rows = [(100, 110, 95, 105)] * 30
    m = _monthly(rows, end="2026-12-01")
    assert len(sh.to_monthly_closed(m, "2026-12-11")) == 29     # 今月（途中）は外す
    assert len(sh.to_monthly_closed(m, "2027-01-05")) == 30


def test_S5_gap_down_black_pair_at_highs():
    up = [(p, p * 1.01, p * 0.99, p * 1.005) for p in np.linspace(900, 1200, 120)]
    rows = up + [(1200, 1212, 1195, 1205), (1180, 1185, 1160, 1165), (1178, 1182, 1150, 1152)]
    d = sh.daily_frame(ohlc_frame(rows))
    assert "下放れ並び黒（次の窓開けの下げで確定）" in sh.danger_signals(d)


# ------------------------------------------------------------ S12 OBV のずれ
def test_S12_new_high_without_obv():
    base = 1000 * np.cumprod(1 + 0.001 + wiggle(150, 0.003, seed=6))
    a = base[-1] * np.cumprod(np.full(20, 1.006))
    b = a[-1] * np.cumprod(np.full(20, 0.996))
    c_seg = b[-1] * np.cumprod(np.full(20, 1.0048))
    c = np.r_[base, a, b, c_seg]
    vol = np.r_[np.full(150, 1e6), np.full(20, 3e6), np.full(20, 3e6), np.full(20, 0.5e6)]
    d = sh.daily_frame(frame(c, vol))
    assert c[-1] > a[-1]
    assert "高値を更新してもOBVが届かない" in sh.danger_signals(d)


# ------------------------------------------------------------ S13 売りのサインの重なり
def test_S13_overlap_counts_distinct_signs(monkeypatch):
    d = sh.daily_frame(frame(1000 + wiggle(200, 5, seed=7)))
    n = len(d)

    def fake(o, h, lo, c, v, vol20, m25, atr, t):
        return {n - 5: ["陰の包み足"], n - 1: ["かぶせ線"]}.get(t, [])

    monkeypatch.setattr(sh.daily, "_candle_tops", fake)
    assert "売りのサインが重なっている（10日で2種類）" in sh.danger_signals(d)

    def same(o, h, lo, c, v, vol20, m25, atr, t):
        return ["かぶせ線"] if t in (n - 5, n - 1) else []

    monkeypatch.setattr(sh.daily, "_candle_tops", same)
    assert not any(x.startswith("売りのサインが重なっている") for x in sh.danger_signals(d))


# ------------------------------------------------------------ M2 年初来・M7 52週高値からの下落率
def test_M2_ytd_start_follows_japanese_rule():
    assert br.ytd_start(pd.Timestamp("2026-02-10")) == pd.Timestamp("2025-01-01")
    assert br.ytd_start(pd.Timestamp("2026-07-01")) == pd.Timestamp("2026-01-01")


def test_M2_ytd_high_is_not_a_52_week_high():
    idx = pd.bdate_range(start="2024-06-03", end="2026-07-10")
    c = np.full(len(idx), 1000.0)
    c[idx < pd.Timestamp("2025-01-01")] = 1500.0     # 2024年はもっと高かった
    c[-1] = 1100.0                                   # 2026年の年初来高値（52週の最高値ではない）
    df = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1e6}, index=idx)
    col = br.BreadthCollector()
    col.add_long("1111.T", df)
    assert col.nh.get("1111.T") == idx[-1].normalize()
    young = df[df.index >= pd.Timestamp("2026-03-02")]             # 年初来の起点より後に上場した扱い
    col.add_long("2222.T", young)
    assert "2222.T" not in col.hl_seen


def test_M7_drawdown_line():
    col = br.BreadthCollector()
    for i in range(120):
        c = 1000 + wiggle(100, 5, seed=i)
        col.add(f"{3000 + i}.T", frame(c))
    n225 = frame(np.r_[np.linspace(30000, 40000, 200), np.linspace(40000, 35000, 45)])
    b = sh.compute_breadth(col, fetch=lambda t: n225 if t == "^N225" else None)
    assert -0.13 < b["n225_drawdown"] < -0.11
    assert any("52週高値から-12.5%（調整かトレンド転換かの分かれ目）" in x for x in br.lines(b))

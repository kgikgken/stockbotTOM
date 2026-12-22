"""フィボナッチ23.6%の枠（stockbot/fib.py）: 波・売られすぎ・見張り（来た・来そう）・止まった・並べ方。"""
import numpy as np
import pandas as pd

from stockbot import fib

S = fib.settings({"mode": "show"})
KITA, KISOU, TOMATTA = fib.KITA, fib.KISOU, fib.TOMATTA


def path(knots, end="2026-12-11"):
    """(本の位置, 終値) の点を直線でつないだ日足。始値は前の日の終値、高値・安値は終値と始値の ±0.2%。"""
    xs, ys = zip(*knots)
    c = np.interp(np.arange(xs[-1] + 1), xs, ys)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.002, "Low": np.minimum(o, c) * 0.998, "Close": c,
                         "Volume": 1e6}, index=pd.bdate_range(end=end, periods=len(c)))


def judge(df, s=S):
    return fib.classify_all(*(df[k].to_numpy() for k in fib.FIELDS), s)


# いであの例の形: 下値2,990 → 高値3,950 → まっすぐ 3,150 まで下げ（RSI は 30 を大きく割る）→ 3,250 → 3,420 へ戻す
IDEA = [(0, 3100), (80, 2990), (120, 3950), (150, 3150), (151, 3150), (153, 3260), (160, 3420)]


def test_last_up_wave_watching_and_stopped():
    d = path(IDEA)
    r = judge(d)
    assert (r["low_i"][146], r["high_i"][146]) == (80, 120)
    assert r["rsi_low"][146] < 15                                       # 下げの途中で売られすぎ
    # 高値から38.2%の線（3,357円）を割った日に「来そう」、23.6%の帯の上（3,265円）に入った日に「来た」。どちらも最初の日だけ
    assert np.flatnonzero(r["kind"] == KISOU).tolist() == [143]
    assert np.flatnonzero(r["kind"] == KITA).tolist() == [146]
    assert (r["zone"][144], r["zone"][147]) == (KISOU, KITA)            # 帯の中にはいるが、もう出した
    # 3,150 で下げ止まり、152本目（3,205円）が前日の高値を超えた陽線。波ごとに1回だけ
    assert np.flatnonzero(r["kind"] == TOMATTA).tolist() == [152]
    assert r["stop_low"][152] == d["Low"].iloc[143:153].min()           # 初めて「来た」に入った日の3本前からの安値


def test_scan_gives_levels_only_when_it_stopped():
    d = path(IDEA)
    got = fib.scan(d.iloc[:153], S)
    assert got["kind"] == "止まった" and (got["low"], got["high"]) == (2990, 3950)
    assert got["entry"] == got["price"] == 3205                         # 今の株価で買う
    assert got["tp"] == 3470 and got["line236"] == 3217                 # 50%の線と23.6%の線（いであの例と同じ）
    assert got["sl"] == round(3150 * 0.998 * 0.99)                      # 止まった所の安値の1%下
    assert abs(got["rr"] - (3470 - 3205) / (3205 - got["sl"])) < 1e-12 and got["rr"] >= 1.5
    assert got["low_date"] == d.index[80].strftime("%Y-%m-%d")
    watching = fib.scan(d.iloc[:147], S)
    assert watching["kind"] == "来た" and "entry" not in watching       # 見張りは買う目安を出さない
    assert fib.scan(d.iloc[:148], S) is None and fib.scan(d.iloc[:154], S) is None    # 2日目は出さない


def test_not_oversold_is_left_out():
    """同じ所まで下げても、途中で何度も戻して RSI が 30 を割っていなければ出さない。"""
    knots = [(0, 3100), (80, 2990), (120, 3950)]
    x, y = 120, 3950
    while y > 3230:                                       # 3日下げて2日戻す、をくり返してゆっくり下げる
        knots += [(x + 3, y - 90), (x + 5, y - 90 + 54)]
        x, y = knots[-1]
    knots += [(x + 2, y + 60)]
    d = path(knots)
    r = judge(d)
    assert np.nanmin(r["rsi_low"]) > 30 and (r["zone"] == KITA).any()
    assert not r["kind"].any()
    assert judge(d, {**S, "rsi_max": 60})["kind"].any()


def test_a_heavy_plunge_is_left_out():
    d = path(IDEA)
    i = 146
    d.iloc[i:, d.columns.get_indexer(["Open", "High", "Low", "Close"])] *= 0.96      # この日だけで −8%近く
    assert d["Close"].iloc[i] / d["Close"].iloc[i - 1] - 1 < -0.045
    d.iloc[i, d.columns.get_loc("Close")] = d["Close"].iloc[i - 1] * 0.925
    quiet = judge(d)
    d.iloc[i, d.columns.get_loc("Volume")] = 4e6                                     # 大商い（ふだんの4倍）
    heavy = judge(d)
    assert quiet["kind"][i:i + 19].any() and not heavy["kind"][i:i + 20].any()


def test_stop_needs_the_target_far_enough():
    """戻しすぎて目標が近いときは「止まった」にしない（損益比1.5以上）。"""
    d = path([(0, 3100), (80, 2990), (120, 3950), (150, 3150), (151, 3150), (152, 3340)])
    assert judge(d)["kind"][152] == 0
    assert judge(d, {**S, "min_rr": 0.1})["kind"][152] == TOMATTA


def test_stop_is_not_taken_after_the_low_broke_or_too_late():
    broke = path([(0, 3100), (80, 2990), (120, 3950), (150, 3100), (152, 2970), (156, 3160)])
    r = judge(broke)
    assert (r["kind"] == KITA).any() and not (r["kind"] == TOMATTA).any()            # 終値が波の下値を割った
    late = path([(0, 3100), (80, 2990), (120, 3950), (147, 3230), (158, 3225), (159, 3222), (161, 3300)])
    r = judge(late)
    j = int(np.flatnonzero(r["zone"] == KITA)[0])
    assert (r["kind"] == KITA).any() and not (r["kind"][j + 11:] == TOMATTA).any()   # 来てから10本を過ぎた


def test_small_wave_and_no_low_before_the_high():
    small = path([(0, 1100), (80, 1000), (110, 1180), (140, 1050)])                  # +18% の波は小さすぎる
    assert not judge(small)["zone"].any()
    down = path([(0, 2000), (100, 1500), (120, 1450)])                               # 確定した安値の前に高値しかない
    r = judge(down)
    assert (r["low_i"] == -1).all() and not r["kind"].any()


def test_old_high_is_not_a_wave():
    r = judge(path([(0, 1000), (10, 950), (50, 1400), (70, 1300), (250, 1290)]))
    assert (r["low_i"][170], r["high_i"][170]) == (10, 50)       # 高値から120本
    assert r["low_i"][171] == -1                                 # 121本たつと波にしない


def test_screen_separates_stopped_from_watching():
    d = path(IDEA)
    deeper = path([(0, 3100), (80, 2990), (120, 3950), (149, 3150), (150, 3130), (151, 3130), (152, 3190)])
    daily = {
        "1111.T": ("A", "機械", d.iloc[:147]),       # 来たの初日
        "2222.T": ("B", "機械", d.iloc[:144]),       # 来そうの初日
        "3333.T": ("C", "機械", d.iloc[:153]),       # 止まった
        "4444.T": ("D", "機械", deeper),             # 止まった
        "5555.T": ("E", "機械", d.iloc[:142]),       # まだ帯の上
    }
    res = fib.screen(daily, S)
    lows = [r["rsi_low"] for r in res["candidates"]]
    assert {r["ticker"] for r in res["candidates"]} == {"3333.T", "4444.T"} and lows == sorted(lows)
    assert [r["ticker"] for r in res["watch"]] == ["1111.T", "2222.T"]               # 来た → 来そう
    assert (res["n"], res["n_watch"], res["n_kita"], res["n_kisou"], res["n_checked"]) == (2, 2, 1, 1, 5)
    one = fib.screen(daily, {**S, "max_list": 1, "max_watch": 1})
    assert len(one["candidates"]) == 1 and len(one["watch"]) == 1 and one["n"] == 2


def test_lookback_limits_the_zigzag():
    # 245本より前に大きな上げの波があっても、直近245本だけで決める
    early = [(0, 1000), (40, 2000), (80, 1650)]
    late = [(k + 80, v) for k, v in [(0, 1650), (100, 1700), (300, 1720)]]
    d = path(early + late[1:])
    assert fib.scan(d, S) is None
    assert judge(d.tail(245))["low_i"][-1] == -1

"""フィボナッチ23.6%の枠（stockbot/fib.py）: ジグザグ・波・区分・初めての日・並べ方。"""
import numpy as np
import pandas as pd

from stockbot import fib

S = fib.settings({"mode": "show"})


def path(knots, end="2026-12-11"):
    """(本の位置, 終値) の点を直線でつないだ終値。"""
    xs, ys = zip(*knots)
    c = np.interp(np.arange(xs[-1] + 1), xs, ys)
    return pd.Series(c, index=pd.bdate_range(end=end, periods=len(c)))


IDEA = [(0, 3100), (30, 2990), (70, 3950), (100, 3150)]      # いであの例: 下値2,990 → 高値3,950 → 下げ


def test_last_up_wave_and_kinds():
    c = path(IDEA).to_numpy()
    res = fib.classify_all(c, S)
    # 高値3,950から38.2%（約3,357円）を割って下げ始めた日が「来そう」の初日、23.6%の上の帯（約3,265円）に入った日が「来た」の初日
    assert res["kind"][93] == fib.KISOU and res["first"][93]
    assert res["kind"][94] == fib.KISOU and not res["first"][94]
    assert res["kind"][96] == fib.KITA and res["first"][96]
    assert res["kind"][97] == fib.KITA and not res["first"][97]
    assert (res["low_i"][96], res["high_i"][96]) == (30, 70)
    assert res["kind"][100] == 0                                  # 18.6% より下に抜けた


def test_scan_gives_levels_only_on_the_first_day():
    s = path(IDEA)
    got = fib.scan(s.iloc[:97], S)
    assert got["kind"] == "来た" and (got["low"], got["high"]) == (2990, 3950)
    assert (got["entry"], got["tp"], got["sl"]) == (3217, 3470, 2960)    # 23.6% ≒ 3,217円（いであの例と同じ）
    assert got["low_date"] == s.index[30].strftime("%Y-%m-%d") and abs(got["swing"] - 960 / 2990) < 1e-9
    assert fib.scan(s.iloc[:98], S) is None                          # 2日目は出さない
    assert fib.scan(s.iloc[:98], {**S, "first_only": False})["kind"] == "来た"


def test_small_wave_and_no_low_before_the_high():
    small = path([(0, 1100), (10, 1000), (40, 1180), (70, 1050)]).to_numpy()   # +18% の波は小さすぎる
    assert not fib.classify_all(small, S)["kind"].any()
    down = path([(0, 2000), (40, 1500), (60, 1450)]).to_numpy()                # 確定した安値の前に高値しかない
    res = fib.classify_all(down, S)
    assert (res["low_i"] == -1).all() and not res["kind"].any()


def test_old_high_is_not_a_wave():
    c = path([(0, 1000), (10, 950), (50, 1400), (70, 1300), (250, 1290)]).to_numpy()
    res = fib.classify_all(c, S)
    assert (res["low_i"][170], res["high_i"][170]) == (10, 50)       # 高値から120本
    assert res["low_i"][171] == -1                                   # 121本たつと波にしない


def test_screen_orders_kita_first_and_by_distance():
    s = path(IDEA)
    daily = {
        "1111.T": ("A", "機械", s.iloc[:95].to_frame("Close")),      # 最後の足は94本目: 来そうの2日目（出さない）
        "2222.T": ("B", "機械", s.iloc[:94].to_frame("Close")),      # 93本目: 来そうの初日
        "3333.T": ("C", "機械", s.iloc[:97].to_frame("Close")),      # 96本目: 来たの初日
        "4444.T": ("D", "機械", s.iloc[:93].to_frame("Close")),      # 92本目: まだ帯の上
    }
    res = fib.screen(daily, S)
    assert [r["ticker"] for r in res["candidates"]] == ["3333.T", "2222.T"]
    assert (res["n"], res["n_kita"], res["n_kisou"], res["n_checked"]) == (2, 1, 1, 4)


def test_lookback_limits_the_zigzag():
    # 245本より前に大きな上げの波があっても、直近245本だけで決める
    early = [(0, 1000), (40, 2000), (80, 1650)]
    late = [(k + 80, v) for k, v in [(0, 1650), (100, 1700), (300, 1720)]]
    s = path(early + late[1:])
    assert fib.scan(s, S) is None
    assert fib.classify_all(s.to_numpy()[-245:], S)["low_i"][-1] == -1

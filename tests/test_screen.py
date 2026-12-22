"""Core/Watch の判定（stockbot/screen.py）と、使う指標（RSI・大商いの急落）。"""
import numpy as np
import pandas as pd

from stockbot import screen
from stockbot.indicators import after_plunge, enrich_technicals, plunge_days, wilder_rsi


def _wilder_full(c, n=14):
    """教科書どおりの Wilder 式（始めから全部の日足で計算する）。"""
    d = np.diff(c)
    up, down = np.maximum(d, 0), np.maximum(-d, 0)
    a, b = up[:n].mean(), down[:n].mean()
    out = np.full(len(c), np.nan)
    for i in range(n, len(d)):
        a, b = (a * (n - 1) + up[i]) / n, (b * (n - 1) + down[i]) / n
        out[i + 1] = 100 * a / (a + b)
    return out


def test_wilder_rsi_matches_the_textbook():
    r = np.random.default_rng(0)
    c = 1000 * np.exp(np.cumsum(r.normal(0, 0.02, 600)))
    got = wilder_rsi(c)
    assert np.isnan(got[:74]).all() and np.isfinite(got[74:]).all()
    assert abs(got[74] - _wilder_full(c[:75])[-1]) < 1e-9          # 75本ちょうどなら教科書と同じ
    assert np.abs(got[100:] - _wilder_full(c)[100:]).max() < 1.0   # 長い日足で計算した値とも、ほとんど変わらない
    # 取った日足の長さが違っても同じ値（日報は4か月分、過去の当てはめは10年分）
    assert wilder_rsi(c[-82:])[-1] == got[-1]
    assert wilder_rsi(np.linspace(100, 200, 80))[-1] == 100.0
    assert np.isnan(wilder_rsi(np.full(80, 100.0))[-1]) and np.isnan(wilder_rsi(c[:74])).all()


def test_plunge_needs_both_the_drop_and_the_volume():
    c, v = np.full(60, 1000.0), np.full(60, 1e6)
    c[30:] = 925.0                                                 # −7.5%
    assert not after_plunge(c, v).any()                            # 出来高がふだん並みなら数えない
    v[30] = 3.5e6
    assert np.flatnonzero(plunge_days(c, v)).tolist() == [30]
    assert np.flatnonzero(after_plunge(c, v)).tolist() == list(range(30, 50))      # その日を含む20本
    c[30:] = 940.0                                                 # −6% は急落に数えない
    assert not after_plunge(c, v).any()


PULLBACK = (0.05, 0.055, 0.045, 0.03, 0.018, 0.008)      # 高値から25日線まで休む


def stock(last, opens=None, rate=0.0016, n=90, lead=PULLBACK, vol=1e6):
    """上昇トレンドの銘柄。最後の数本（lead ＋ last）は、その時の25日線からの離れ（割合）で決める。"""
    rel = (*lead, *last)
    c = list(1000 * np.exp(rate * np.arange(n - len(rel))))
    for x in rel:
        c.append(sum(c[-24:]) / 25 * (1 + x) / (1 - (1 + x) / 25))      # 入れた後の25日線から x だけ離れる値
    c = np.array(c)
    o = np.r_[c[0], c[:-1]] if opens is None else np.asarray(opens(c), dtype=float)
    df = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.004, "Low": np.minimum(o, c) * 0.996, "Close": c,
                       "Volume": float(vol)}, index=pd.bdate_range(end="2026-12-22", periods=n))
    return enrich_technicals(df)


UP, DOWN = (-0.001, 0.004), (0.004, 0.001)               # 最後の日が上げ（下げ止まり）・下げ


def test_turned_up_is_core_and_still_falling_is_watch():
    up = stock(UP)
    got = screen.judge_pullback("1111.T", up)
    assert got["class"] == "core"
    close, high, low = up["Close"].iloc[-1], up["High"].tail(20).max(), up["Low"].tail(5).min()
    assert got["entry"] == int(close) and got["tp"] == int(high)
    assert got["sl"] == int(min(low * 0.995, up["ma25"].iloc[-1] * 0.975))
    assert got["rr"] == (got["tp"] - got["entry"]) / (got["entry"] - got["sl"]) >= 1.5
    falling = stock(DOWN)
    assert screen.judge_pullback("1111.T", falling)["class"] == "watch"
    # 前の日より高くても、陰線（高く始まって下げた）なら、まだ見張り
    faded = stock(UP, opens=lambda c: np.r_[c[0], c[:-2], c[-1] * 1.01])
    assert faded["Close"].iloc[-1] > faded["Close"].iloc[-2]
    assert screen.judge_pullback("1111.T", faded)["class"] == "watch"


def test_far_from_the_line_or_weak_is_out():
    assert screen.judge_pullback("1111.T", stock((-0.001, 0.013))) is None                 # 25日線から1%を超えて上
    df = stock(UP)
    df.loc[df.index[-1], "rsi"] = 39.9                                                    # 40 を割ったら強さが切れた
    assert screen.judge_pullback("1111.T", df) is None
    df.loc[df.index[-1], "rsi"] = 40.0
    assert screen.judge_pullback("1111.T", df) is not None
    df.loc[df.index[-1], "rsi"] = 70.0                                                    # 上限はない
    assert screen.judge_pullback("1111.T", df) is not None


def test_near_target_and_heavy_plunge_are_out():
    # 直近20日の高値がすぐ上: 目標までの幅が損切りまでの1.5倍に届かない
    near = stock((0.004, 0.0, 0.003), lead=(), rate=0.0004)
    assert screen.trade_levels(near)["rr"] < 1.5 and screen.judge_pullback("1111.T", near) is None
    df = stock(UP)
    c = df["Close"].to_numpy()
    i = len(df) - 12
    df.iloc[i - 1, df.columns.get_loc("Close")] = c[i] / 0.92                             # 12本前に −8%
    df.iloc[i, df.columns.get_loc("Volume")] = 5e6
    assert after_plunge(df["Close"], df["Volume"])[-1] and screen.judge_pullback("1111.T", df) is None


def test_smoothness_orders_by_r2_and_puts_unknown_last():
    rows = [{"tq": {"r2": 0.8}}, {"tq": {"ok": False}}, {"tq": {"r2": 0.95}}, {}]
    assert [screen.smoothness(r) for r in rows] == [0.8, -1.0, 0.95, -1.0]

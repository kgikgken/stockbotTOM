"""6通目（新天地流）の過去の再現: 本番と同じ範囲の日足・週足を作れているか。"""
import numpy as np
import pandas as pd

from stockbot import backtest_sh as bs
from stockbot.config import CFG


def _series(start="2025-01-06", n=400):
    d = pd.bdate_range(start, periods=n).values.astype("datetime64[D]")
    c = np.arange(n, dtype=float) + 100
    return bs.Series(d, c - 0.5, c + 1, c - 1, c, np.full(n, 1000.0))


def test_monday():
    assert bs._monday(np.datetime64("2026-12-17")) == np.datetime64("2026-12-14")   # 木→月
    assert bs._monday(np.datetime64("2026-12-14")) == np.datetime64("2026-12-14")
    assert bs._monday(np.datetime64("2026-12-20")) == np.datetime64("2026-12-14")   # 日→その週の月


def test_daily_input_is_one_year_up_to_the_day_before():
    s = _series()
    t, D = np.datetime64("2026-03-04"), np.datetime64("2026-03-05")
    d = bs.daily_input(s, t, D)
    assert d.index[-1] == pd.Timestamp(t)
    assert d.index[0] >= pd.Timestamp("2025-03-05") and d.index[0] <= pd.Timestamp("2025-03-07")


def test_weekly_input_adds_the_unfinished_week_from_daily_bars():
    s = _series()
    wd = pd.date_range("2016-01-04", "2026-03-02", freq="W-MON").values.astype("datetime64[D]")
    n = len(wd)
    ws = bs.Series(wd, np.ones(n), np.ones(n) * 2, np.ones(n) * 0.5, np.ones(n), np.ones(n))
    t, D = np.datetime64("2026-03-04"), np.datetime64("2026-03-05")     # 水→木。3/2（月）の週は途中
    w = bs.weekly_input(ws, s, t, D)
    assert w.index[-2] == pd.Timestamp("2026-02-23")                    # 済んだ週は週足
    last = w.iloc[-1]
    assert w.index[-1] == pd.Timestamp("2026-03-02")
    k = np.searchsorted(s.dates, np.datetime64("2026-03-02"))
    assert last["Open"] == s.o[k] and last["Close"] == s.c[k + 2] and last["Volume"] == 3000.0
    assert w.index[0] >= pd.Timestamp("2016-03-05")                     # 10年前から
    # 月曜の朝の日報: 前の週は済んだ週、途中の週は無い
    w2 = bs.weekly_input(ws, s, np.datetime64("2026-03-06"), np.datetime64("2026-03-09"))
    assert w2.index[-1] == pd.Timestamp("2026-03-02")


def test_liquid_on_uses_turnover_and_a_full_window():
    s = _series()
    turn = np.full(len(s.c), 5e8)
    assert bs.liquid_on(s, np.datetime64("2026-03-04"), np.datetime64("2026-03-05"), turn)
    turn[:] = 1e8
    assert not bs.liquid_on(s, np.datetime64("2026-03-04"), np.datetime64("2026-03-05"), turn)
    turn[:] = 5e8
    assert not bs.liquid_on(s, np.datetime64("2025-02-14"), np.datetime64("2025-02-17"), turn)   # 上場して30本


def test_long_scoring_is_added_to_buy_picks_only():
    """20営業日で終わる候補も、長く持つ採点では目標まで見る。前に作った候補の表にも同じ列を付けられる。"""
    n = 160
    d = pd.bdate_range("2025-01-06", periods=n).values.astype("datetime64[D]")
    c = np.r_[np.full(20, 100.0), np.linspace(100, 125, n - 20)]
    topix = np.linspace(2000, 2100, n)
    C = np.column_stack([c, topix])
    h = {"dates": d, "tickers": ["1111.T", bs.TOPIX_ETF], "O": C, "H": C * 1.001, "L": C * 0.999, "C": C, "V": C}
    s, t = (bs._series(h, j, d) for j in (0, 1))
    day = str(d[10])
    short = bs.outcome(s, t, day, False, 100.0, 117.0, 94.0, bs.HOLD)
    long = bs.long_outcome(s, t, day, "sh_buy", 100.0, 117.0, 94.0)
    assert (bs.HOLD, bs.HOLD_LONG) == (20, 120) == (CFG["run"]["hold_days"], CFG["run"]["hold_days_sh_buy"])
    assert short["status"] == "期限" and short["days"] == 20
    assert long["status_long"] == "目標到達" and abs(long["ret_long"] - 17) < 1e-9 and long["days_long"] > 100
    e = int(np.searchsorted(d, np.datetime64(long["exit_date_long"])))
    assert abs(long["topix_long"] - (topix[e] / topix[10] - 1) * 100) < 1e-9
    assert bs.long_outcome(s, t, day, "sh_bottom", np.nan, 117.0, 94.0) == {}
    old = pd.DataFrame([{"date": day, "list": "sh_buy", "ticker": "1111.T", "entry": 100.0, "tp": 117.0, "sl": 94.0},
                        {"date": day, "list": "sh_bottom", "ticker": "1111.T", "entry": np.nan, "tp": 117.0, "sl": 94.0}])
    got = bs.rescore(h, old)
    assert got.loc[0, "status_long"] == "目標到達" and pd.isna(got.loc[1, "status_long"])

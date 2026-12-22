"""フィボナッチの枠の過去の当てはめ（stockbot/backtest_fib.py）: 本番の判定と同じになるか。"""
import numpy as np
import pandas as pd

from stockbot import backtest, backtest_fib, fib

S = fib.settings({"mode": "show"})
W = S["lookback"]


def _walk(seed, n):
    """40本ごとに上げ・下げの勢いが変わる四本値と出来高（ときどき大商い）。"""
    r = np.random.default_rng(seed)
    regimes = np.repeat(r.normal(0, 0.012, n // 40 + 1), 40)[:n]
    c = 1000 * np.exp(np.cumsum(regimes + r.normal(0, 0.018, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 0.004, n))
    h = np.maximum(o, c) * (1 + np.abs(r.normal(0, 0.006, n)))
    lo = np.minimum(o, c) * (1 - np.abs(r.normal(0, 0.006, n)))
    v = 1e6 * np.exp(r.normal(0, 0.5, n))
    return o, h, lo, c, v


def test_no_stopped_day_is_missed_by_the_quick_check():
    """may_stop は必要条件だけ: 本番の判定で「止まった」になる日は、必ず残っている。"""
    n_hits = 0
    for seed in range(12):
        o, h, lo, c, v = _walk(seed, 520)
        ok = backtest_fib.may_stop(o, h, c, v, S)
        for t in range(80, len(c)):
            a = max(0, t - W + 1)
            res = fib.classify_all(o[a:t + 1], h[a:t + 1], lo[a:t + 1], c[a:t + 1], v[a:t + 1], S)
            if res["kind"][-1] == fib.TOMATTA:
                n_hits += 1
                assert ok[t], (seed, t)
        assert ok.mean() < 0.4                      # ほとんどの日は先に外せる
    assert n_hits >= 5


def test_run_finds_the_stop_and_checks_it_with_the_report_rules():
    n = 400
    idx = pd.bdate_range(end="2025-12-25", periods=n)
    # いであの例の形を後ろに置く: 下値2,990 → 高値3,950 → 3,150 へ下げて止まり、そのあと戻す
    knots = [(0, 3100), (n - 130, 3100), (n - 110, 2990), (n - 70, 3950), (n - 40, 3150), (n - 39, 3150), (n - 37, 3260),
             (n - 1, 3900)]
    xs, ys = zip(*knots)
    c = np.interp(np.arange(n), xs, ys)
    cols = {"9768.T": c, "1111.T": 1500 * np.ones(n), "1306.T": 2000 * np.exp(np.linspace(0, 0.05, n))}
    tickers = list(cols)
    C = np.column_stack([cols[t] for t in tickers])
    O = np.vstack([C[0], C[:-1]])
    h = {"dates": idx.values.astype("datetime64[D]"), "tickers": tickers, "O": O, "H": np.maximum(O, C) * 1.002,
         "L": np.minimum(O, C) * 0.998, "C": C, "V": np.full(C.shape, 1e6)}
    uni = pd.DataFrame({"ticker": ["9768.T", "1111.T"], "name": ["いであ", "横ばい"], "sector": ["サービス業"] * 2})
    shown, allr = backtest_fib.run(h, uni, str(idx[200].date()), str(idx[-5].date()), S, log=lambda m: None)
    assert len(shown) == len(allr) == 1
    got = shown.iloc[0]
    assert (got["ticker"], got["kind"], got["rank"]) == ("9768.T", "止まった", 1)
    # 本番の関数で、その日までの日足だけで判定しても同じ日・同じ値で出る（次の日には出ない）
    d = list(idx).index(pd.Timestamp(got["data_date"]))
    df = pd.DataFrame({f: h[k][:, 0] for f, k in zip(fib.FIELDS, "OHLCV")}, index=idx)
    prod = fib.scan(df.iloc[:d + 1], S)
    assert prod["kind"] == "止まった" and (prod["entry"], prod["tp"], prod["sl"]) == (got["entry"], got["tp"], got["sl"])
    assert fib.scan(df.iloc[:d + 2], S) is None
    # 答え合わせ（日報のルール）: 次の日から、今の株価の指値
    st, fi, fill, ei, ex = backtest.evaluate(O[:, 0], h["H"][:, 0], h["L"][:, 0], c, d + 1, got["entry"], got["tp"],
                                             got["sl"], False, 20, 5)
    assert got["status"] == st == "目標到達" and abs(got["ret"] - (ex / fill - 1) * 100) < 1e-9

"""フィボナッチの枠の過去の当てはめ（stockbot/backtest_fib.py）: 本番の判定と同じになるか。"""
import numpy as np
import pandas as pd

from stockbot import backtest, backtest_fib, fib

S = fib.settings({"mode": "show"})


def _walk(seed, n):
    r = np.random.default_rng(seed)
    regimes = np.repeat(r.normal(0, 0.012, n // 40 + 1), 40)[:n]          # 40本ごとに上げ・下げの勢いが変わる
    return 1000 * np.exp(np.cumsum(regimes + r.normal(0, 0.015, n)))


def test_windows_match_running_the_production_function_each_day():
    for seed in range(6):
        c = _walk(seed, 420)
        got = backtest_fib.classify_windows(c, S)
        W = S["lookback"]
        n_hits = 0
        for t in range(len(c)):
            s0 = max(0, t - W + 1)
            want = fib.classify_all(c[s0:t + 1], S)
            k = t - s0
            assert got["kind"][t] == want["kind"][k], (seed, t)
            assert got["first"][t] == want["first"][k], (seed, t)
            if want["low_i"][k] >= 0:
                assert (got["low_i"][t], got["high_i"][t]) == (want["low_i"][k] + s0, want["high_i"][k] + s0)
                assert abs(got["pos"][t] - want["pos"][k]) < 1e-12
            else:
                assert got["low_i"][t] == -1
            n_hits += int(got["kind"][t] > 0 and got["first"][t])
        assert n_hits > 0


def test_run_finds_the_first_day_and_checks_it_with_the_report_rules():
    n = 400
    idx = pd.bdate_range(end="2025-12-25", periods=n)
    # いであの例の形を後ろに置く: 下値2,990 → 高値3,950 → 3,150 へ下げ、そのあと戻す
    knots = [(0, 3100), (n - 120, 3100), (n - 90, 2990), (n - 50, 3950), (n - 20, 3150), (n - 1, 3600)]
    xs, ys = zip(*knots)
    c = np.interp(np.arange(n), xs, ys)
    flat = 1500 * np.ones(n)
    topix = 2000 * np.exp(np.linspace(0, 0.05, n))
    cols = {"9768.T": c, "1111.T": flat, "1306.T": topix}
    tickers = list(cols)
    C = np.column_stack([cols[t] for t in tickers])
    h = {"dates": idx.values.astype("datetime64[D]"), "tickers": tickers, "O": C.copy(), "H": C * 1.002,
         "L": C * 0.998, "C": C, "V": np.full(C.shape, 1e6)}
    uni = pd.DataFrame({"ticker": ["9768.T", "1111.T"], "name": ["いであ", "横ばい"], "sector": ["サービス業"] * 2})
    shown, allr = backtest_fib.run(h, uni, str(idx[200].date()), str(idx[-5].date()), S, log=lambda m: None)
    assert set(shown["ticker"]) == {"9768.T"}
    first = shown.sort_values("data_date").iloc[0]
    assert first["kind"] == "来そう" and first["rank"] == 1
    kita = shown[shown["kind"] == "来た"].iloc[0]
    assert (kita["entry"], kita["tp"], kita["sl"]) == (3217, 3470, 2960)
    # 本番の関数で、その日までの足だけで判定しても同じ日に出る
    d = list(idx).index(pd.Timestamp(kita["data_date"]))
    got = fib.scan(pd.Series(c[:d + 1], index=idx[:d + 1]), S)
    assert got["kind"] == "来た" and got["entry"] == kita["entry"]
    assert fib.scan(pd.Series(c[:d + 2], index=idx[:d + 2]), S) is None
    # 答え合わせ（日報のルール）: 次の日の寄りで 23.6% の線の指値
    st, fi, fill, ei, ex = backtest.evaluate(h["O"][:, 0], h["H"][:, 0], h["L"][:, 0], c, d + 1, kita["entry"],
                                             kita["tp"], kita["sl"], False, 20, 5)
    assert kita["status"] == st and abs(kita["ret"] - (ex / fill - 1) * 100) < 1e-9

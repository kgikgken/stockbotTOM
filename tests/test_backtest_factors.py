"""別の選び方の確かめ（stockbot/backtest_factors.py）: 選ぶ順番と成績の数え方。"""
import numpy as np
import pandas as pd

from stockbot import backtest_factors as bf


def _hist():
    idx = pd.bdate_range("2016-12-01", "2018-06-29")
    n = len(idx)
    tickers, cols = [], {k: [] for k in "OHLCV"}
    r = np.random.default_rng(1)
    for i in range(12):
        drift = 0.001 * i                          # i が大きいほど上がり続ける
        noise = 0.001 + 0.001 * (i % 4)            # 値動きの大きさは4通り
        c = 1000 * np.exp(np.cumsum(drift + r.normal(0, noise, n)))
        if i == 3:                                  # 最初に買う日の前の1か月だけ大きく下げる
            k = np.searchsorted(idx, np.datetime64("2018-01-04")) + 1
            c[k - 20:k] *= np.linspace(1.0, 0.8, 20)
            c[k:] *= 0.8
        o = c * 1.0
        tickers.append(f"{1000 + i}.T")
        for key, val in zip("OHLCV", (o, c * 1.01, c * 0.99, c, np.full(n, 1e6))):
            cols[key].append(val)
    tickers.append(bf.TOPIX_ETF)
    t = 1000 * np.exp(np.cumsum(np.full(n, 0.0003)))
    for key, val in zip("OHLCV", (t, t, t, t, np.full(n, 1e6))):
        cols[key].append(val)
    h = {k: np.column_stack(v) for k, v in cols.items()}
    h["dates"] = idx.values.astype("datetime64[D]")
    h["tickers"] = tickers
    uni = pd.DataFrame({"ticker": tickers[:-1], "name": tickers[:-1], "sector": "機械"})
    return h, uni


def test_ranks_and_returns(monkeypatch):
    monkeypatch.setattr(bf, "TOP_N", 3)
    monkeypatch.setattr(bf, "LAST_SELL", "2018-06-29")
    monkeypatch.setattr(bf, "MIN_AVG_TURNOVER", 0)
    h, uni = _hist()
    months, chosen = bf.run(h, uni, log=lambda m: None)
    first = chosen[chosen["buy"] == months["buy"].iloc[0]]
    assert months["buy"].iloc[0] == "2018-01-05"
    assert first[first["pattern"] == "mom"]["ticker"].tolist() == ["1011.T", "1010.T", "1009.T"]
    assert first[first["pattern"] == "rev"]["ticker"].iloc[0] == "1003.T"
    lowvol = first[first["pattern"] == "lowvol"]["ticker"].tolist()
    assert all(int(t[:4]) % 4 == 0 for t in lowvol)              # 値動きのいちばん小さい組
    # 成績: 買う日の寄りから20営業日目の引け、10銘柄（ここでは3銘柄）の平均から手数料を引く
    m0 = months.iloc[0]
    d = h["dates"]
    bi = int(np.searchsorted(d, np.datetime64("2018-01-05")))
    rets = [(h["C"][bi + 19, int(t[:4]) - 1000] / h["O"][bi, int(t[:4]) - 1000] - 1) * 100
            for t in first[first["pattern"] == "mom"]["ticker"]]
    assert abs(m0["mom"] - (np.mean(rets) - bf.COST)) < 1e-9
    assert months["buy"].tolist()[1] == str(d[bi + 20])           # 次の回は売った日の次の営業日に買う
    s = bf.summarize(months)
    assert set(s["pattern"]) == set(bf.PATTERNS) | {"pool"}

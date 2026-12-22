"""過去の再現（stockbot/backtest.py）が本番と同じ判定・同じ答え合わせになるか。"""
import zlib

import numpy as np
import pandas as pd
import pytest

import shintenchi.scan
from stockbot import backtest, data, market, record, screen
from stockbot.screen import Refs

SECTORS = ["電気機器", "機械", "情報・通信業", "食料品", "医薬品", "小売業", "銀行業", "建設業"]
END = pd.Timestamp("2026-12-11")
N_BARS = 560          # 右肩上がりの足切り（直近240本）を測れるよう、2年分ほど作る


def _long_stock(t, n=N_BARS):
    """きれいな上昇（ときどき押す）・横ばいからの急騰・ランダムの3種類。"""
    r = np.random.default_rng(zlib.crc32(t.encode()))
    kind = int(r.integers(0, 3))
    vol = r.uniform(0.006, 0.015)
    if kind == 0:
        steps = r.normal(r.uniform(0.001, 0.0025), vol, n)
        k = int(r.integers(20, 60))
        while k < n:
            m = int(r.integers(5, 11))
            steps[k:k + m] -= r.uniform(0.006, 0.012)
            k += int(r.integers(35, 75))
    elif kind == 1:
        steps = r.normal(0, vol, n)
        s0 = int(r.integers(330, 470))
        steps[s0:] += r.uniform(0.004, 0.008)
        k = s0 + int(r.integers(15, 30))
        while k < n:
            m = int(r.integers(5, 10))
            steps[k:k + m] -= r.uniform(0.008, 0.014)
            k += int(r.integers(25, 50))
    else:
        steps = r.normal(r.uniform(-0.0005, 0.0015), vol, n)
    c = r.uniform(500, 3000) * np.exp(np.cumsum(steps))
    o = c * (1 + r.normal(0, vol / 2, n))
    wick = np.abs(r.normal(0, vol, n))
    h = np.maximum(o, c) * (1 + np.abs(r.normal(0, vol / 2, n)))
    lo = np.minimum(o, c) * (1 - wick)
    v = np.abs(r.normal(1.2e6, 3e5, n))
    return pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": v.round()},
                        index=pd.bdate_range(end=END, periods=n))


@pytest.fixture(scope="module")
def hist():
    syn = {}
    for i in range(150):
        t = f"L{i:04d}.T"
        d = _long_stock(t)
        if i % 29 == 0:
            d = d.iloc[300:]                       # 上場して日が浅い（260本）
        if i % 31 == 0:
            d = d.drop(d.index[len(d) // 2])      # 1日だけ足が無い
        syn[t] = d
    idx = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in syn.values()])))
    tickers = list(syn)
    arr = {f: pd.DataFrame({t: syn[t][f] for t in tickers}, index=idx).to_numpy() for f in backtest.FIELDS}
    r = np.random.default_rng(3)
    us = np.column_stack([400 * np.exp(np.cumsum(r.normal(0, 0.015, len(idx)))) for _ in range(4)]
                         + [18 + r.normal(0, 4, len(idx)), 4.3 + r.normal(0, 0.5, len(idx))])
    h = {"dates": idx.values.astype("datetime64[D]"), "tickers": tickers, "O": arr["Open"], "H": arr["High"],
         "L": arr["Low"], "C": arr["Close"], "V": arr["Volume"], "us_dates": idx.values.astype("datetime64[D]"),
         "us_tickers": backtest.US_TICKERS, "us_close": us}
    uni = pd.DataFrame({"ticker": tickers, "name": tickers, "sector": [SECTORS[i % 8] for i in range(len(tickers))]})
    return h, uni, syn, idx


def test_same_picks_as_screen_all(hist, monkeypatch):
    """本番（右肩上がりの足切りは config どおり filter・standard）と同じ候補になる。"""
    h, uni, syn, idx = hist
    state = {}

    def fake_download(tks, period=None, interval="1d", **kw):
        back = pd.DateOffset(years=2) if period == "2y" else pd.DateOffset(months=4)
        start = state["D"] - back
        parts = {}
        for tk in ([tks] if isinstance(tks, str) else tks):
            w = syn[tk][(syn[tk].index >= start) & (syn[tk].index <= state["t"])]
            if len(w):
                parts[tk] = w.assign(**{"Adj Close": w["Close"]})[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
        out = pd.concat(parts, axis=1)
        out.columns.names = ["Ticker", "Price"]
        return out

    monkeypatch.setattr(data.yf, "download", fake_download, raising=False)
    monkeypatch.setitem(__import__("sys").modules, "yfinance", data.yf)    # shintenchi は関数の中で import する
    monkeypatch.setattr(data, "BATCH_PAUSE", 0)
    monkeypatch.setattr(shintenchi.scan.time, "sleep", lambda s: None)
    assert backtest.default_variants() == ("standard",)
    refs = Refs(universe=uni, earnings=pd.DataFrame(), credit=pd.DataFrame())
    days = [idx[k] for k in range(300, N_BARS - 1, 13)]
    res = backtest.replay(h, uni, str(days[0].date()), str(days[-1].date()), sample=0, log=lambda m: None,
                          variants=("off", "standard"))
    picks = res["picks"]
    n_picks = {"core": 0, "watch": 0}
    n_removed = 0
    for t in days:
        state.update(t=t, D=idx[idx.get_loc(t) + 1])
        core, watch, extras = screen.screen_all({"regime": "neutral"}, refs, cutoff=t.date())
        prod = [(r["class"], r["ticker"], r["entry_price"], r["tp"], r["sl"], round(r["rr"], 9), r["rsi"])
                for r in core + watch]
        day = picks[(picks["data_date"] == str(t.date())) & (picks["variant"] == "standard")]
        mine = [(r.list, r.ticker, r.entry, r.tp, r.sl, round(r.rr, 9), round(r.rsi, 1)) for r in day.itertuples()]
        assert prod == mine, t
        for r in core + watch:
            n_picks[r["class"]] += 1
            assert r["rr"] >= 1.5 and r["rsi"] >= 40
        n_removed += len(extras["trend_quality"]["removed"])
    assert min(n_picks.values()) >= 3 and n_removed >= 3   # Core も Watch も、外した候補もある
    assert len(picks[picks["variant"] == "off"]) > len(picks[picks["variant"] == "standard"])
    for _, g in picks[picks["variant"] == "standard"].groupby(["data_date", "list"]):
        assert g["tq_r2"].is_monotonic_decreasing          # きれいさ（R²）の高い順


def test_replay_takes_the_regime_of_the_report_day(hist):
    h, uni, syn, idx = hist
    res = backtest.replay(h, uni, str(idx[200].date()), str(idx[205].date()), sample=0, log=lambda m: None)
    want = backtest.regimes(h, h["dates"][201:207])
    assert res["days"]["report_day"].tolist() == want["date"].tolist()
    assert res["days"]["regime"].tolist() == want["regime"].tolist()


def test_regime_matches_the_daily_report(hist, monkeypatch):
    h, *_ = hist
    for k in (100, 200, 248):
        d = h["dates"][k]
        j = np.searchsorted(h["us_dates"], d)
        vals = {t: (h["us_close"][j - 1, i], (h["us_close"][j - 1, i] / h["us_close"][j - 2, i] - 1) * 100)
                for i, t in enumerate(h["us_tickers"])}
        monkeypatch.setattr(market, "fetch_last_and_change", lambda t, period="5d": vals[t])
        want = market.calc_market_summary()
        got = backtest.regimes(h, np.array([d])).iloc[0]
        assert (got["score"], got["regime"]) == (want["score"], want["regime"])


def test_evaluate_matches_record_rules():
    r = np.random.default_rng(5)
    for n_case in range(400):
        n = int(r.integers(1, 30))
        c = 1000 * np.exp(np.cumsum(r.normal(0, 0.03, n)))
        o = c * (1 + r.normal(0, 0.01, n))
        hi = np.maximum(o, c) * (1 + np.abs(r.normal(0, 0.02, n)))
        lo = np.minimum(o, c) * (1 - np.abs(r.normal(0, 0.02, n)))
        bars = pd.DataFrame({"Open": o, "High": hi, "Low": lo, "Close": c}, index=pd.bdate_range("2026-01-05", periods=n))
        kind = ["core", "short"][n_case % 2]
        entry = float(np.floor(c[0] * r.uniform(0.95, 1.02))) if kind == "core" else np.nan
        tp = float(np.floor(c[0] * r.uniform(1.0, 1.1)))
        sl = float(np.floor(c[0] * r.uniform(0.9, 0.99))) if kind == "core" else np.nan
        want = record.evaluate_pick({"list": kind, "entry": entry, "tp": tp, "sl": sl}, bars, 3 if kind == "short" else 20, 5)
        st, fi, fill, ei, ex = backtest.evaluate(o, hi, lo, c, 0, entry, tp, sl, kind == "short", 3 if kind == "short" else 20, 5)
        assert st == want["status"]
        if st in ("目標到達", "損切り", "期限"):
            assert round((ex / fill - 1) * 100, 2) == want["ret_pct"]
            assert bars.index[fi].strftime("%Y-%m-%d") == want["fill_date"]


def test_break_even_exit():
    from stockbot.backtest_exits import ST_BE, evaluate_be
    # 寄りで100で買い、3日続けて買値より上で引け、4日目に買値まで下げる
    o = np.array([100.0, 101, 102, 103, 101])
    h = np.array([101.0, 103, 104, 105, 102])
    l = np.array([99.5, 100.5, 101, 102, 99])
    c = np.array([100.5, 102, 103, 104, 100])
    st, fi, fill, ei, ex = evaluate_be(o, h, l, c, 0, np.nan, 120, 95, True, 20, 5, 3)
    assert (st, ei, ex) == (ST_BE, 4, 100.0)
    # 同じ値動きでも、今のルール（be なし）なら損切り（95）に届かず続く
    st0, *_ = evaluate_be(o, h, l, c, 0, np.nan, 120, 95, True, 20, 5, 0)
    assert st0 == "途中"
    # 2日しか続かなければ上げない
    c2 = np.array([100.5, 102, 99.8, 104, 100])
    st2, *_ = evaluate_be(o, h, l, c2, 0, np.nan, 120, 95, True, 20, 5, 3)
    assert st2 == "途中"
    # 窓を開けて買値より下に始まったら寄りで売る
    o3 = o.copy(); o3[4] = 98.0
    l3 = l.copy(); l3[4] = 97.0
    st3, _, _, _, ex3 = evaluate_be(o3, h, l3, c, 0, np.nan, 120, 95, True, 20, 5, 3)
    assert (st3, ex3) == (ST_BE, 98.0)


def test_break_even_off_equals_the_current_rule():
    from stockbot.backtest_exits import evaluate_be
    r = np.random.default_rng(9)
    for k in range(300):
        n = int(r.integers(1, 30))
        c = 1000 * np.exp(np.cumsum(r.normal(0, 0.03, n)))
        o = c * (1 + r.normal(0, 0.01, n))
        hi = np.maximum(o, c) * (1 + np.abs(r.normal(0, 0.02, n)))
        lo = np.minimum(o, c) * (1 - np.abs(r.normal(0, 0.02, n)))
        market = k % 2 == 1
        entry = np.nan if market else float(np.floor(c[0] * r.uniform(0.95, 1.02)))
        tp, sl = float(np.floor(c[0] * 1.06)), float(np.floor(c[0] * 0.95))
        assert evaluate_be(o, hi, lo, c, 0, entry, tp, sl, market, 20, 5, 0) == \
            backtest.evaluate(o, hi, lo, c, 0, entry, tp, sl, market, 20, 5)

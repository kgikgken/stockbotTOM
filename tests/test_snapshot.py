"""日報の文面のスナップショット（作った株価で日報を作り、保存した文面と比べる）。

意図して文面や判定を変えたときは、文面の差を確かめてから作り直す:
    UPDATE_SNAPSHOT=1 python -m pytest tests/test_snapshot.py
"""
import os
import types
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import shintenchi.scan
from stockbot import data, market, pipeline
from stockbot.screen import Refs

SNAP = Path(__file__).parent / "snapshots" / "messages.txt"
END = pd.Timestamp("2026-12-11")


def _rng(key):
    return np.random.default_rng(zlib.crc32(key.encode()))


def _stock(t, n=250):
    r = _rng(t)
    up, vol, k, dn = r.uniform(0.001, 0.006), r.uniform(0.006, 0.02), int(r.integers(4, 16)), r.uniform(-0.014, -0.001)
    c = r.uniform(500, 3000) * np.exp(np.cumsum(np.r_[r.normal(up, vol, n - k), r.normal(dn, vol, k)]))
    o = c * (1 + r.normal(0, vol / 2, n))
    wick = np.abs(r.normal(0, vol, n))
    if r.random() < 0.3:
        wick[-1] = 3 * vol
    h = np.maximum(o, c) * (1 + np.abs(r.normal(0, vol / 2, n)))
    lo = np.minimum(o, c) * (1 - wick)
    v = np.abs(r.normal(1.2e6, 2e5, n))
    if r.random() < 0.5:
        v[-20:] = np.linspace(1.5e6, 0.6e6, 20)
        v[-2:] = 1.0e6
    if r.random() < 0.1:
        c[-1], o[-1] = c[-2] * 0.965, c[-2] * 0.99
        lo[-1], h[-1], v[-1] = c[-1] * 0.95, max(o[-1], c[-1]) * 1.002, v[-2] * 2.5
    return pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": v.round()},
                        index=pd.bdate_range(end=END, periods=n))


TICKERS = [f"S{i:04d}.T" for i in range(250)]
STOCKS = {t: _stock(t) for t in TICKERS}
MARKET = {"DIA": (430, 433), "QQQ": (520, 518), "IWM": (225, 226.5), "SOXX": (240, 236), "^VIX": (18, 19.2), "^TNX": (4.2, 4.25)}


def _single(t, period, interval):
    if t in STOCKS and period == "4mo":
        df = STOCKS[t].tail(82)
    elif t in STOCKS and period == "1y":
        df = STOCKS[t]
    else:
        n = 250 if period == "1y" else 5
        if t in MARKET:
            a, b = MARKET[t]
            c = np.r_[np.full(n - 1, a), b]
        else:
            c = 1000 * np.exp(np.cumsum(_rng(t).normal(0, 0.012, n)))
        df = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6},
                          index=pd.bdate_range(end=END, periods=n))
    df = df.assign(**{"Adj Close": df["Close"]})[["Adj Close", "Close", "High", "Low", "Open", "Volume"]]
    df.columns = pd.MultiIndex.from_tuples([(c, t) for c in df.columns], names=["Price", "Ticker"])
    return df


def _batch(tickers, period, interval):
    parts = {}
    for t in tickers:
        d = STOCKS[t]
        if period == "4mo":
            d = d.tail(82)
        if interval == "1wk":
            d = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            back = _stock(t + "w", 520 - len(d))
            back.index = pd.date_range(end=d.index[0] - pd.Timedelta(days=7), periods=len(back), freq="W-FRI")
            back = back * (d["Open"].iloc[0] / back["Close"].iloc[-1])
            d = pd.concat([back, d])
        parts[t] = d.assign(**{"Adj Close": d["Close"]})
    out = pd.concat(parts, axis=1)
    out.columns.names = ["Ticker", "Price"]
    return out


def fake_download(tickers, period=None, interval="1d", **kw):
    if isinstance(tickers, str):
        return _single(tickers, period, interval)
    return _batch(list(tickers), period, interval)


def build(monkeypatch):
    fake = types.SimpleNamespace(download=fake_download)
    for mod in (data, market):
        monkeypatch.setattr(mod, "yf", fake)
    monkeypatch.setitem(__import__("sys").modules, "yfinance", fake)    # shintenchi は関数の中で import する
    monkeypatch.setattr(shintenchi.scan.time, "sleep", lambda s: None)
    monkeypatch.setattr(data, "BATCH_PAUSE", 0)
    sectors = ["電気機器", "機械", "情報・通信業", "食料品", "医薬品", "小売業", "銀行業", "建設業"]
    uni = pd.DataFrame({"ticker": TICKERS, "name": [f"合成{i:04d}" for i in range(len(TICKERS))],
                        "sector": [sectors[i % len(sectors)] for i in range(len(TICKERS))]})
    earnings = pd.DataFrame({"ticker": ["S0001.T"], "earnings_date": [pd.Timestamp("2026-12-14").date()]})
    refs = Refs(universe=uni, earnings=earnings, credit=pd.DataFrame())
    return pipeline.build_report(refs=refs, today="2026-12-14", cutoff=END.date())


def test_messages_match_the_snapshot(monkeypatch):
    rep = build(monkeypatch)
    assert data.HISTORY_BATCH > 0                                # 日足はまとめて取る
    text = "".join(f"===== MESSAGE {i} =====\n{m}\n\n" for i, m in enumerate(rep.messages, 1))
    assert rep.extras["n_fetched"] == len(TICKERS)
    assert len(rep.messages) == 3
    tqi = rep.extras["trend_quality"]
    assert tqi["mode"] == "filter" and tqi["candidates"] > 0 and not tqi["skipped"]
    assert rep.core and rep.watch                                # 外す側は tests/test_trend_quality.py で確かめる
    assert all(r["rr"] >= 1.5 and r["rsi"] >= 40 for r in rep.core + rep.watch)
    assert rep.fib_result is not None and rep.fib_result["n_checked"] > 0
    assert "S0001.T" not in "".join(rep.messages[:2])           # 決算の3日前なので出ない
    if os.getenv("UPDATE_SNAPSHOT") or not SNAP.exists():
        SNAP.write_text(text, encoding="utf-8")
    assert text == SNAP.read_text(encoding="utf-8")


def test_one_by_one_gives_the_same_messages(monkeypatch):
    """日足をまとめて取っても、1銘柄ずつ取っても（2025-11 版の取り方）同じ文面になる。"""
    from stockbot import screen
    batch = build(monkeypatch).messages
    monkeypatch.setattr(screen, "HISTORY_BATCH", 0)
    single = build(monkeypatch).messages
    assert batch == single

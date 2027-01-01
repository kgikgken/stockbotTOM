"""bnf/（B・N・F の判断を写す）の計算の確かめ。"""
import numpy as np
import pandas as pd
import pytest

from bnf import prices, records, scene
from bnf.features import Bars, compute, load, market, sector_table


def _bars(n=300, k=12, seed=0) -> Bars:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2004-01-05", periods=n)
    t = [f"{1000 + i}.T" for i in range(k)]
    c = 300 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, k)), axis=0))
    o = c * (1 + rng.normal(0, 0.005, c.shape))
    h, lo = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    v = rng.integers(1_000_000, 5_000_000, c.shape).astype(float)
    fr = [pd.DataFrame(x, index=idx, columns=t) for x in (o, h, lo, c, v)]
    ix = {s: pd.DataFrame({"Open": o[:, 0], "High": h[:, 0], "Low": lo[:, 0], "Close": c[:, 0], "Volume": v[:, 0]}, index=idx)
          for s in ("^N225", "^GSPC", "^IXIC", "^DJI")}
    return Bars(idx.values.astype("datetime64[D]"), t, *fr, pd.DataFrame(1.0, index=idx, columns=t), ix)


def test_features_by_hand():
    b = _bars()
    f = compute(b)
    d, t = b.C.index[100], "1003.T"
    c = b.C[t]
    assert f["ret1"].at[d, t] == pytest.approx(c.iloc[100] / c.iloc[99] - 1)
    assert f["dev25"].at[d, t] == pytest.approx(c.iloc[100] / c.iloc[76:101].mean() - 1)
    assert f["vr"].at[d, t] == pytest.approx(b.V[t].iloc[100] / b.V[t].iloc[75:100].mean())
    assert f["pos"].at[d, t] == pytest.approx((c.iloc[100] - b.L[t].iloc[100]) / (b.H[t].iloc[100] - b.L[t].iloc[100]))
    assert f["on"].at[d, t] == pytest.approx(b.O[t].iloc[101] / c.iloc[100] - 1)
    assert f["hi60"].at[d, t] == pytest.approx(c.iloc[100] / b.H[t].iloc[41:101].max() - 1)


def test_nothing_but_next_day_uses_the_future():
    """あとの日の足を変えても、翌日の結果の列のほかは変わらない。"""
    a, b = _bars(), _bars()
    d = a.C.index[150]
    for x in (b.O, b.H, b.L, b.C, b.V):
        x.iloc[151:] *= 1.7
    fa, fb = compute(a), compute(b)
    for k in fa:
        same = np.allclose(fa[k].loc[d], fb[k].loc[d], equal_nan=True)
        assert same != (k in ("on", "nx_high", "nx_close")), k


def test_price_of_the_time(tmp_path):
    """分割の前の日は当時の値段に戻る。分割の日からはそのまま。"""
    b = _bars(k=3)
    days = b.dates
    xi = np.stack([b.index[s][["Open", "High", "Low", "Close", "Volume"]].to_numpy() for s in ("^N225", "^GSPC", "^IXIC", "^DJI")], axis=1)
    np.savez(tmp_path / "p.npz", dates=days.astype("int64"), tickers=np.array(b.tickers), **{k: getattr(b, k).to_numpy() for k in "OHLCV"},
             sp_ticker=np.array(["1000.T", "1001.T"]), sp_date=days[[50, 50]].astype("int64"), sp_ratio=np.array([2.0, 0.001]),
             ix_dates=days.astype("int64"), ix_tickers=np.array(["^N225", "^GSPC", "^IXIC", "^DJI"]), IX=xi)
    g = load(str(tmp_path / "p.npz"))
    f = compute(g)
    c = b.C
    assert f["px"].iat[49, 0] == pytest.approx(c.iat[49, 0] * 2)
    assert f["px"].iat[50, 0] == pytest.approx(c.iat[50, 0])
    assert f["px"].iat[49, 1] == pytest.approx(c.iat[49, 1] * 0.001)
    assert f["px"].iat[49, 2] == pytest.approx(c.iat[49, 2])


def test_market_nights():
    """前の晩と、持ち越した晩の米国を取り違えない。"""
    b = _bars()
    f = compute(b)
    d = b.C.index[120]
    u = b.index["^GSPC"]["Close"]
    m = market(b, f, d)
    assert m["sp500_prev"] == pytest.approx(u.iloc[119] / u.iloc[118] - 1)
    assert m["sp500_next"] == pytest.approx(u.iloc[120] / u.iloc[119] - 1)


def test_records_add_up():
    """本人が書いた損益を足すと、本人が書いた資産に合う。"""
    p = records.pnl()
    for _, g in p.groupby((p["date"].diff().dt.days > 60).cumsum()):
        k = g.dropna(subset=["asset_man"]).reset_index(drop=True)
        for i in range(1, len(k)):
            between = g[(g["date"] > k.at[i - 1, "date"]) & (g["date"] <= k.at[i, "date"])]
            if between["pnl_man"].notna().all():
                assert k.at[i - 1, "asset_man"] + between["pnl_man"].sum() == pytest.approx(k.at[i, "asset_man"])
    h = records.holds()
    assert h[h["kind"] == "hold"].groupby("date").size().tolist() == [46, 41, 26, 27, 26]
    assert h["next_morning_man"].sum() == 2225


def test_scene_hides_names_and_dates():
    b = _bars()
    f = compute(b)
    sec = pd.Series(["鉄鋼", "銀行業", "建設業"] * 4, index=b.tickers)
    d = b.C.index[150]
    s = scene.scene(b, f, sec, d, b.tickers[:5])
    assert "1000" not in s and str(d.date()) not in s and "2004" not in s
    assert s.count("| 鉄鋼 |") == 2
    t = sector_table(f, sec, d)
    assert list(t["ret1"]) == sorted(t["ret1"], reverse=True)


def test_only_the_refused_are_fetched_again(monkeypatch):
    calls = []

    def fake(part, log, **kw):
        calls.append(list(part))
        return object(), (set(part[:1]) if len(calls) == 1 else set())

    monkeypatch.setattr(prices, "_fetch", fake)
    monkeypatch.setattr(prices.time, "sleep", lambda s: None)
    got = []
    assert prices._all(list("abcd"), lambda m: None, lambda raw, t: got.append(t), "x", size=2) == []
    assert sorted(got) == list("abcd") and calls == [["a", "b"], ["c", "d"], ["a"]]

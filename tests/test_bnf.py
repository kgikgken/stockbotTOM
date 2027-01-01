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


def test_rule_matches_the_plan():
    from bnf import rule

    u = pd.DataFrame({"ret1": [0.03, 0.03, 0.0], "vr": [2.0, 1.0, 1.0], "tov": [2e9, 2e9, 2e8], "pos": [0.9, np.nan, 0.1],
                      "dev25": [0.1, 0.1, -0.1], "hi60": [-0.01, np.nan, -0.3], "hi20": [-0.01, -0.02, -0.2]})
    assert rule.conditions(u).sum(axis=1).tolist() == [6, 4, 0]
    # アセット・マネジャーズ 2004-04-12: 71.2万円 → 81.2万円（値幅10万円のストップ高）、熊谷組は +50円だがストップ高ではない
    c, h, p = pd.Series([812000.0, 370.0]), pd.Series([812000.0, 398.0]), pd.Series([712000.0, 320.0])
    assert rule.limit_up(c, h, p).tolist() == [True, False]


def test_nightly_money():
    """30に足りない日は、残りを現金として数える。費用は持った分だけ。"""
    from bnf import backtest as B

    d = pd.Timestamp("2010-01-05")
    rows = [(d, d, f"{i}.T", i, 5, 0.03, 0.0, 0, 0, 0) for i in range(1, 16)] + [(d, d, "ALL", 0, 900, 0.001, 0.0, 0, 0, 0)]
    p = pd.DataFrame(rows, columns=["date", "next", "ticker", "rank", "k", "on", "nc", "ret1", "dev25", "vr"])
    n = B.nightly(p)
    assert n.at[d, "held"] == pytest.approx(0.5) and n.at[d, "gross"] == pytest.approx(0.015)
    s = B.summarize(n, pd.Series(True, index=[d]), None, ("2010-01-01", "2010-12-31"), "x", 0.001)
    assert s["per_night"] == pytest.approx(0.029) and s["worst"] == pytest.approx(0.0145)


def test_picks_use_only_the_close(monkeypatch):
    """選ぶのに翌日の足は使わない。成績は次の寄り。"""
    from bnf import backtest as B

    b = _bars(k=12)
    b.V.iloc[200] *= 3
    b.C.iloc[200] = b.C.iloc[199] * 1.05
    b.H.iloc[200] = b.C.iloc[200] * 1.01
    b.L.iloc[200] = b.C.iloc[199] * 0.99
    sec = pd.Series("鉄鋼", index=b.tickers)
    d = b.C.index[200]
    span = (str(d.date()), str(d.date()))
    monkeypatch.setattr(B, "TOV25", 0.0)
    a = B.picks(b, compute(b), sec, span)
    assert (a["ticker"] != "ALL").sum() > 0
    for x in (b.O, b.H, b.L, b.C, b.V):
        x.iloc[201:] *= 1.1
    z = B.picks(b, compute(b), sec, span)
    assert a["ticker"].tolist() == z["ticker"].tolist()
    t = a["ticker"].iloc[0]
    assert z["on"].iloc[0] == pytest.approx(b.O[t].iloc[201] / b.C[t].iloc[200] - 1)


def test_quiz_scenes_and_score(tmp_path):
    """問題に銘柄名・日付が出ない。答えどおりなら満点、でたらめなら満点にならない。"""
    import json

    from bnf import quiz

    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2003-06-02", "2008-12-30")
    h = records.holds()
    mine = [f"{c}.T" for c in h.loc[h["date"].isin(pd.to_datetime(["2004-04-14", "2005-03-02"])) & h["code"].notna(), "code"].unique()][:40]
    t = mine + [f"{9000 + i}.X" for i in range(120)]
    c = 500 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(idx), len(t))), axis=0))
    o = c * (1 + rng.normal(0, 0.005, c.shape))
    hi, lo = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    v = rng.integers(2_000_000, 9_000_000, c.shape).astype(float)
    fr = [pd.DataFrame(x, index=idx, columns=t) for x in (o, hi, lo, c, v)]
    ix = {s: pd.DataFrame({"Open": o[:, 0], "High": hi[:, 0], "Low": lo[:, 0], "Close": c[:, 0], "Volume": v[:, 0]}, index=idx)
          for s in ("^N225", "^GSPC", "^IXIC", "^DJI")}
    b = Bars(idx.values.astype("datetime64[D]"), t, *fr, pd.DataFrame(1.0, index=idx, columns=t), ix)
    sec = pd.Series([["鉄鋼", "建設業", "銀行業", "機械"][i % 4] for i in range(len(t))], index=t)
    quiz.write(b, compute(b), sec, tmp_path, lambda m: None)
    q = (tmp_path / "bnf_test_questions.md").read_text(encoding="utf-8")
    a = json.loads((tmp_path / "bnf_test_answers.json").read_text(encoding="utf-8"))
    for word in ("2004", "2005", "2007", "2008", "神戸製鋼", "ソフトバンク", ".T", "リーマン"):
        assert word not in q, word
    assert q.count("| 01 |") == len(a["select"]) == 3 and len(a["judge"]) == 11
    full = {x["id"]: x["answer"] for x in a["select"]} | {x["id"]: x["answer"][0] for x in a["judge"]}
    r = quiz.score(a, full)
    assert r["銘柄の合計"][0] == r["銘柄の合計"][1] and r["判断の合計"] == (11, 11)
    assert quiz.score(a, {})["判断の合計"][0] == 0


def _rehearsal_files(tmp_path, change=None):
    """作り物の日足・5分足・指数。change(D, F, X) で、あとの値動きを変えられる。"""
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2026-08-03", "2026-12-30")
    t = pd.read_csv("data/universe_jpx.csv")["ticker"].astype(str).tolist()[:150]
    k, n = len(t), len(days)
    c = 900 * np.exp(np.cumsum(rng.normal(0.001, 0.025, (n, k)), axis=0))
    o = np.vstack([c[:1], c[:-1]]) * (1 + rng.normal(0, 0.006, (n, k)))
    h, lo = np.maximum(o, c) * 1.004, np.minimum(o, c) * 0.996
    v = rng.integers(4_000_000, 40_000_000, (n, k)).astype(float)
    hm = [f"{a:02d}:{m:02d}" for a in range(9, 16) for m in range(0, 60, 5) if "09:00" <= f"{a:02d}:{m:02d}" <= "11:25" or "12:30" <= f"{a:02d}:{m:02d}" <= "15:25"]
    fd = [d for d in days if d >= pd.Timestamp("2026-11-04")]
    times = np.array([np.datetime64(f"{d.date()}T{x}") for d in fd for x in hm])
    m = len(hm)
    w = np.linspace(0, 1, m)[:, None]
    C5 = np.vstack([o[days.get_loc(d)] * (1 - w) + c[days.get_loc(d)] * w for d in fd])
    O5 = np.vstack([np.vstack([o[days.get_loc(d)][None], C5[i * m:(i + 1) * m - 1]]) for i, d in enumerate(fd)])
    V5 = np.vstack([np.repeat(v[days.get_loc(d)][None] * 0.9 / m, m, axis=0) for d in fd])
    D = dict(O=o, H=h, L=lo, C=c, V=v)
    F = dict(O=O5, H=np.maximum(O5, C5), L=np.minimum(O5, C5), C=C5, V=V5)
    idx = np.stack([np.stack([o[:, j], h[:, j], lo[:, j], c[:, j], v[:, j]], axis=1) for j in range(6)], axis=1)
    X = dict(x_N225=np.stack([F[q][:, 0] for q in "OHLC"], axis=1), y_N225=np.stack([D[q][:, 0] for q in "OHLC"], axis=1),
             x_1306=np.stack([F[q][:, 1] for q in "OHLC"], axis=1), y_1306=np.stack([D[q][:, 1] for q in "OHLC"], axis=1))
    if change:
        change(days, times, D, F, X, idx)
    dd = days.values.astype("datetime64[D]").astype("int64")
    np.savez(tmp_path / "d.npz", dates=dd, tickers=np.array(t), **D, sp_ticker=np.array([], dtype="U6"), sp_date=np.array([], dtype="int64"), sp_ratio=np.array([]),
             ix_dates=dd, ix_tickers=np.array(["^N225", "^GSPC", "^IXIC", "^DJI", "^VIX", "JPY=X"]), IX=idx)
    np.savez(tmp_path / "f.npz", times=times.astype("datetime64[m]").astype("int64"), tickers=np.array(t), **F)
    tt = times.astype("datetime64[m]").astype("int64")
    np.savez(tmp_path / "x.npz", t_N225=tt, d_N225=dd, t_1306=tt, d_1306=dd, **X)
    return [str(tmp_path / q) for q in ("d.npz", "f.npz", "x.npz")]


def _scene_of(files, day):
    from stockbot.data import load_universe

    from bnf import rehearsal as R
    from bnf.features import load as load_bars, sectors

    b = load_bars(files[0], fix=False)
    f5 = R.Five(files[1], b)
    with np.load(files[2]) as z:
        ix = {k: z[k] for k in z.files}
    u = R.snap(b, f5, sectors(load_universe(), b.tickers), day)
    c = R.choose(u)
    return R.market_text(b, ix, u, day) + R.sector_text(u) + R.table(c, [str(i) for i in range(len(c))]), R.machine(c)


def test_rehearsal_scene_knows_nothing_after_1450(tmp_path):
    day = np.datetime64("2026-11-20")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()

    def later(days, times, D, F, X, idx):
        i = days.get_loc(pd.Timestamp(day))
        for k in "HLCV":
            D[k][i] *= 1.08                                     # その日の日足（始値のほか）は、14:50 にはまだ分からない
        for k in "OHLCV":
            D[k][i + 1:] *= 1.1
        w = times >= np.datetime64("2026-11-20T14:50")
        for k in "OHLCV":
            F[k][w] *= 1.1
        X["x_N225"][w] *= 1.1
        X["y_N225"][i, 1:] *= 1.08
        X["y_N225"][i + 1:] *= 1.1
        idx[i:] *= 1.1                                          # その晩の米国も、まだ分からない

    a = _scene_of(_rehearsal_files(tmp_path / "a"), day)
    assert a == _scene_of(_rehearsal_files(tmp_path / "b", later), day)

    def earlier(days, times, D, F, X, idx):
        F["C"][times == np.datetime64("2026-11-20T14:45")] *= 1.03

    assert a != _scene_of(_rehearsal_files(tmp_path / "c", earlier), day)


def test_rehearsal_files_and_returns(tmp_path):
    """伏せるべきものが場面に出ない。成績は 15:00 の値段から次の日の始値まで。"""
    from bnf import rehearsal as R

    files = _rehearsal_files(tmp_path)
    R.build(*files, tmp_path / "out", lambda m: None)
    key = pd.read_csv(tmp_path / "out" / "bnf_rehearsal_key.csv", dtype={"n": str})
    night = pd.read_csv(tmp_path / "out" / "bnf_rehearsal_nights.csv")
    assert sorted(night["q"]) == [f"Q{i:02d}" for i in range(1, len(night) + 1)] and (key.groupby("q")["machine"].sum() == R.PICKS).all()
    for a in range(1, 5):
        s = (tmp_path / "out" / f"bnf_rehearsal_scene_{a}.md").read_text(encoding="utf-8")
        assert "2026-" not in s and ".T" not in s and s.count("\n## Q") == (night["ai"] == a).sum()
        d = pd.to_datetime(night.loc[night["ai"] == a, "day"]).sort_values()
        assert (d.diff().dropna().dt.days >= 4).all()                                     # とびとびの日
    with np.load(files[0]) as z, np.load(files[1]) as y:
        r = key.iloc[7]
        j, di = list(z["tickers"]).index(r["ticker"]), z["dates"].astype("datetime64[D]")
        buy = y["C"][y["times"].astype("datetime64[m]") == np.datetime64(f"{r['day']}T14:55"), j][0]
        nxt = z["O"][np.searchsorted(di, np.datetime64(r["day"])) + 1, j]
    assert r["r_open"] == pytest.approx(nxt / buy - 1, abs=2e-6)


def test_price_limits_of_today():
    from bnf import rehearsal as R

    assert R.width(np.array([99.0, 100.0, 699.0, 999.0, 1000.0, 4999.0, 12000.0])).tolist() == [30, 50, 100, 150, 300, 700, 3000]


def test_rehearsal_adds_big_names_only_on_falling_days():
    from bnf import rehearsal as R

    n = 200
    rng = np.random.default_rng(1)
    u = pd.DataFrame({"sec": ["鉄鋼", "銀行業"] * (n // 2), "ret1": rng.uniform(0.001, 0.05, n), "pos": 0.8, "vr": 2.0, "dev25": 0.02, "hi60": -0.01, "hi20": -0.01,
                      "px": 500.0, "tov": np.linspace(13e8, 900e8, n), "shares": rng.uniform(1e5, 1e7, n), "stop": False}, index=[f"{i}.T" for i in range(n)])
    up = R.choose(u)
    assert (up["ret1"] > 0).all() and len(up) <= 75
    down = u.assign(ret1=np.where(np.arange(n) % 10 == 0, u["ret1"], -u["ret1"]))
    c = R.choose(down)
    top = u["tov"].sort_values(ascending=False).index[:R.BIG]
    assert set(top) <= set(c.index) and (c["ret1"] < 0).sum() >= 20
    assert len(R.machine(c)) == R.PICKS


def test_rehearsal_score_by_hand():
    from bnf import rehearsal as R

    key = pd.DataFrame([(q, f"{i:02d}", f"{q}{i}.T", int(i <= 20), 0.01 if i <= 10 else 0.0, 0.0, 0.0) for q in ("Q01", "Q02") for i in range(1, 31)],
                       columns=["q", "n", "ticker", "machine", "r_open", "r_0915", "r_close"])
    nights = pd.DataFrame({"day": ["2026-11-05", "2026-11-04"], "q": ["Q01", "Q02"], "ai": 1, "cand_open": 0.0033, "mkt_open": [0.001, 0.003], "mkt_0915": 0.0,
                           "mkt_close": 0.0, "topix_open": [0.01, 0.0], "topix_1500": [110.0, 100.0]})
    picks = [f"{i:02d}" for i in range(1, 21)]
    d, r = R.score(key, nights, {"Q01": {"regime": "上げ", "hold": 50, "picks": picks}, "Q02": {"regime": "下げ", "hold": 0, "picks": picks + ["01", "99"]}})
    assert d["day"].tolist() == ["2026-11-04", "2026-11-05"] and d["n"].tolist() == [20, 20]
    assert r["ai_open"] == pytest.approx(0.005) and r["A_edge"] == pytest.approx(0.003) and r["ai_vs_mach"] == 0
    assert r["B_total"] == pytest.approx(0.5 * (0.005 - 0.001)) and r["topix_total"] == pytest.approx(110 * 1.01 / 100 - 1)
    assert not r["B"]


def test_regime_lines():
    from bnf import up

    ix = pd.bdate_range("2020-01-01", periods=420)
    c = pd.Series(np.linspace(100, 160, 420), index=ix)
    c.iloc[300:303] = c.iloc[299] * np.array([0.93, 0.86, 0.80])                         # 急落
    c.iloc[303:330] = c.iloc[302] * np.linspace(1.01, 1.12, 27)                          # 戻りの途中（高値からは遠い）
    x = pd.DataFrame({"Open": c, "High": c * 1.002, "Low": c * 0.998, "Close": c})
    r = up.regime(x)
    assert (r.iloc[100:300] == "上げ").all() and (r.iloc[:59] == "").all()
    assert r.iloc[302] == "急落" and r.iloc[325] == "ふつう"
    cut_ = up.regime(x.iloc[:303])
    assert cut_.equals(r.iloc[:303])                                                     # その日より先の足を見ていない


def test_up_nights_against_the_index():
    from bnf import up

    ix = pd.bdate_range("2020-01-01", periods=6)
    n = {10: pd.DataFrame({"gross": .01, "held": 1.0, "all": .004}, index=ix)}
    e = pd.DataFrame({"on": .002, "day": .003}, index=ix)
    reg = pd.Series(["上げ", "ふつう", "上げ", "上げ", "下げ", "急落"], index=ix)
    s = up.compare(n, reg, e, ("2020-01-01", "2020-12-31"), "x").set_index("費用")
    later = 1.003 / 1.002
    assert s.loc[0.0, "晩"] == 3
    assert np.isclose(s.loc[0.0, "入れ替え 年"], ((1.01 * later) ** 3 * 1.003 ** 3) ** (245 / 6) - 1)
    assert np.isclose(s.loc[0.001, "ほかは現金 年"], (1.009 ** 3) ** (245 / 6) - 1)
    assert np.isclose(s.loc[0.0, "TOPIX 年"], 1.003 ** 245 - 1)
    assert up.tick(pd.Series([2999.0, 4000.0, 9000.0])).tolist() == [1, 5, 10]

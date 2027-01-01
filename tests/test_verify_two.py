"""2つの案の確かめ（docs/verify_plan_2027-01-01.md）の数え方のテスト。"""
import numpy as np
import pandas as pd
import pytest

from stockbot import backtest_big as big
from stockbot import backtest_events as be
from stockbot.backtest import TOPIX_ETF


@pytest.mark.parametrize("title,kind", [
    ("自己株式取得に係る事項の決定に関するお知らせ", "buyback"),
    ("自己株式の取得及び自己株式の消却に関するお知らせ", "buyback"),
    ("自己株式の取得及び自己株式立会外買付取引（ToSTNeT-3）による自己株式の買付けに関するお知らせ", "buyback"),
    ("自己株式立会外買付取引（ToSTNeT-3）による自己株式の買付けに関するお知らせ", None),          # 前に決めた枠の実行
    ("自己株式の市場買付に関するお知らせ", None),                                                # 買った分の報告
    ("自己株式取得に係る事項の決定に関するお知らせ（会社法第165条第2項の規定による定款の定めに基づく自己株式の取得）", "buyback"),
    ("自己株式の取得枠拡大に関するお知らせ", None),
    ("自己株式立会外買付取引(ToSTNeT-3)による自己株式の買付け価格確定のお知らせ", None),
    ("株式会社マキタとの資本・業務提携の解消、並びに自己株式の取得及び自己株式立会外取引（ToSTNeT-3）による買付け", "buyback"),
    ("自己株式取得に係る事項の決定及び自己株式消却に係る事項の決定に関するお知らせ", "buyback"),
    ("自己株式の取得状況に関するお知らせ", None),
    ("自己株式の取得結果及び取得終了に関するお知らせ", None),
    ("自己株式の消却に関するお知らせ", None),
    ("自己株式の取得に係る事項の一部変更に関するお知らせ", None),
    ("（訂正）自己株式の取得に関するお知らせ", None),
    ("譲渡制限付株式報酬としての自己株式の処分に関するお知らせ", None),
    ("配当予想の修正（増配）に関するお知らせ", "div_up"),
    ("剰余金の配当（増配）に関するお知らせ", "div_up"),
    ("配当予想の修正（減配）に関するお知らせ", None),
    ("連結子会社（株式会社ＰＡＬＴＡＣ）の剰余金の配当（増配）に関するお知らせ", None),
    ("株主提案（増配）に関する当社取締役会の意見", None),
    ("剰余金の配当（復配）に関するお知らせ", "div_up"),
    ("配当予想の修正に関するお知らせ", None),
])
def test_classify(title, kind):
    got = be.classify(title)
    assert (kind in got) if kind else not got


def test_both_kinds():
    assert be.classify("配当予想の修正（増配）並びに自己株式の取得に関するお知らせ") == {"buyback", "div_up"}


def test_ticker():
    assert be.to_ticker("72030") == "7203.T"
    assert be.to_ticker("130A0") == "130A.T"
    assert be.to_ticker("25935") is None        # 優先株など（末尾が 0 でない）


DATES = np.arange("2017-01-02", "2026-01-10", dtype="datetime64[D]")
DATES = DATES[np.isin((DATES.astype("datetime64[D]").view("int64") + 3) % 7, range(5))]   # 平日だけ


def test_reaction_day():
    d = DATES
    i = int(np.searchsorted(d, np.datetime64("2020-03-10")))
    assert be.reaction_index(d, pd.Timestamp("2020-03-10 14:59")) == i
    assert be.reaction_index(d, pd.Timestamp("2020-03-10 15:00")) == i + 1
    assert d[be.reaction_index(d, pd.Timestamp("2020-03-14 10:00"))] == np.datetime64("2020-03-16")   # 土曜
    k = int(np.searchsorted(d, np.datetime64("2024-12-10")))
    assert be.reaction_index(d, pd.Timestamp("2024-12-10 15:10")) == k       # 15:30 まで取引できる
    assert be.reaction_index(d, pd.Timestamp("2024-12-10 15:30")) == k + 1


def _world(n=30, seed=0):
    rng = np.random.default_rng(seed)
    T = len(DATES)
    c = 1000 * np.exp(np.cumsum(rng.normal(0, .01, (T, n)), axis=0))
    o = c * (1 + rng.normal(0, .002, (T, n)))
    v = np.full((T, n), 1e6)
    tick = [f"{1000 + i}.T" for i in range(n)]
    h = {"dates": DATES, "tickers": tick, "O": o, "C": c, "V": v, "H": c, "L": c}
    dd = DATES[::250]
    e = {"div_ok": tick, "div_tickers": [t for t in tick for _ in dd], "div_dates": np.tile(dd, n),
         "div_amounts": np.repeat(np.linspace(0, 50, n), len(dd))}
    tc = 2000 * np.exp(np.cumsum(rng.normal(0, .008, T)))
    topix = (DATES, tc * 1.001, tc, {TOPIX_ETF: (np.array([DATES[500]]), np.array([20.0]))})
    return h, e, topix


def test_scores_use_only_the_past():
    h, e, topix = _world()
    a = be.panel(h, e, DATES)
    cut = 900
    h2 = {**h, "C": h["C"].copy(), "O": h["O"].copy(), "V": h["V"].copy()}
    h2["C"][cut + 1:] *= 3
    h2["V"][cut + 1:] = 1
    e2 = {**e, "div_amounts": np.where(e["div_dates"] > DATES[cut], 999.0, e["div_amounts"])}
    b = be.panel(h2, e2, DATES)
    sa, ta = be.scores(a)
    sb, tb = be.scores(b)
    np.testing.assert_allclose(sa[: cut + 1], sb[: cut + 1])
    assert (ta[: cut + 1] == tb[: cut + 1]).all()
    assert .2 < ta[cut].mean() < .45                                      # だいたい上位3分の1


def test_score_direction():
    h, e, topix = _world()
    p = be.panel(h, e, DATES)
    s, _ = be.scores(p)
    i = 1200
    assert np.corrcoef(s[i], p["divy"][i])[0, 1] > .3                      # 利回りが高いほど高い点
    assert np.corrcoef(s[i], p["ret60"][i])[0, 1] < -.3                    # 下げているほど高い点


def test_trade_dates_and_returns():
    h, e, topix = _world()
    p = be.panel(h, e, DATES)
    day = pd.Timestamp("2021-06-15")
    ev = pd.DataFrame([{"kind": "buyback", "ticker": "1005.T", "day": day, "ts": day + pd.Timedelta(hours=15, minutes=30), "tost": False, "n": 1}])
    r = be.build(p, topix, ev, log=lambda m: None).iloc[0]
    d = int(np.searchsorted(DATES, np.datetime64("2021-06-15")))
    assert r["react"] == str(DATES[d + 1]) and r["buy"] == str(DATES[d + 2]) and r["sell"] == str(DATES[d + 31])
    j = 5
    div = sum(a for x, a, t in zip(e["div_dates"], e["div_amounts"], e["div_tickers"]) if t == "1005.T" and DATES[d + 2] < x <= DATES[d + 31])
    want = ((h["C"][d + 31, j] + div) / h["O"][d + 2, j] - 1) * 100
    tp = (topix[2][d + 31] / topix[1][d + 2] - 1) * 100
    assert r["ret"] == pytest.approx(want) and r["topix"] == pytest.approx(tp)
    assert r["excess"] == pytest.approx(want - .2 - tp)


def test_no_overlap():
    x = pd.DataFrame({"ticker": ["a", "a", "a", "b"], "b": [10, 30, 41, 12], "s": [39, 59, 70, 41]})
    assert be.no_overlap(x).index.tolist() == [0, 3, 2]


def test_planted_edge_is_found_and_noise_is_not():
    """上位の銘柄だけ発表の後に上がる世界では合格し、何も無い世界では合格しない。"""
    for edge, want in ((.0015, "合格"), (.0, "不合格")):
        h, e, topix = _world(n=60, seed=3)
        rng = np.random.default_rng(1)
        p = be.panel(h, e, DATES)
        _, top = be.scores(p)
        ev, C, O = [], h["C"].copy(), h["O"].copy()
        for i in range(300, len(DATES) - 40, 2):
            j = int(rng.integers(60))
            if top[i - 1, j] and edge:
                up = np.exp(np.cumsum(np.r_[np.zeros(1), np.full(29, edge)]))
                C[i + 1:i + 31, j] *= up
                O[i + 1:i + 31, j] *= up
                C[i + 31:, j] *= up[-1]
                O[i + 31:, j] *= up[-1]
            day = pd.Timestamp(DATES[i])
            ev.append({"kind": "buyback", "ticker": f"{1000 + j}.T", "day": day, "ts": day + pd.Timedelta(hours=11), "tost": False, "n": 1})
        h2 = {**h, "C": C, "O": O}
        p2 = be.panel(h2, e, DATES)
        rows = be.build(p2, topix, pd.DataFrame(ev), log=lambda m: None)
        t = be.stats(be.no_overlap(rows[rows["top"]]))
        a = be.stats(be.no_overlap(rows))
        got = be.verdict(t, a)["level"]
        assert (got == want) if edge else (got != "合格"), (edge, t)


def test_calendar_time_matches_simple_case():
    h, e, topix = _world()
    p = be.panel(h, e, DATES)
    x = pd.DataFrame([{"ticker": "1000.T", "b": 800, "s": 829}])
    c = be.calendar_time(p, topix, x)
    assert c["days"] == 30 and c["held"] == 1


def test_big_old_period_uses_its_own_days():
    i = big.buy_index(DATES, ("2017-06-01", "2018-06-01"))
    assert DATES[i[0]] >= np.datetime64("2017-06-01") and DATES[i[-1] + 19] <= np.datetime64("2018-06-01")
    assert set(np.diff(i)) == {20}


def test_big_verdict_needs_every_line():
    n = 110
    buy = [str(x) for x in pd.date_range("2009-01-05", periods=n, freq="29D").strftime("%Y-%m-%d")]
    rng = np.random.default_rng(0)
    topix = rng.normal(.6, 4, n)
    m = pd.DataFrame({"buy": buy, "topix": topix, "B_all": topix + rng.normal(0, .5, n), "mix": topix + 1 + rng.normal(0, 1, n)})
    assert big.verdict(m, m)["pass"]
    m["mix"] = m["topix"] - 1
    assert not big.verdict(m, m)["pass"]


def test_history_before_topix_is_kept_for_the_first_picks():
    """1306.T の足が始まる前の株価も、52週高値と配当利回りの計算に残す（休業日の行は外す）。"""
    h, e, topix = _world()
    v = h["V"].copy()
    v[100] = 0                                                             # 休業日の行（出来高が無い）
    out = big.on_calendar({**h, "V": v}, DATES[400:])
    assert out["dates"][0] == DATES[0] and DATES[100] not in out["dates"] and len(out["dates"]) == len(DATES) - 1


def test_wrong_scale_dividends_are_dropped(tmp_path):
    """株価の半分を超える配当（単位の誤り）は外し、ふつうの配当は残す。"""
    n = 30
    d = DATES[:n].astype("int64")
    f = tmp_path / "x.npz"
    one = np.full((n, 2), 1000.0)
    np.savez_compressed(f, dates=d, tickers=np.array(["1.T", "2.T"]), O=one, H=one, L=one, C=one, V=one, us_dates=np.array([], dtype="int64"),
                        us_tickers=np.array([], dtype="<U1"), us_close=np.zeros((0, 0)), div_ok=np.array(["1.T", "2.T"]),
                        div_tickers=np.array(["1.T", "2.T"]), div_dates=d[[10, 10]], div_amounts=np.array([30.0, 90000.0]))
    _, e = big.load_prices(str(f), log=lambda m: None)
    assert e["div_tickers"] == ["1.T"] and e["div_amounts"].tolist() == [30.0]


def test_buying_at_once_never_uses_the_open_before_the_news():
    """参考の「すぐ買う」: 場中の発表は次の営業日の寄り、引けの後の発表は次の営業日の寄り、寄り前の発表はその日の寄り。"""
    h, e, topix = _world()
    p = be.panel(h, e, DATES)
    day = pd.Timestamp("2021-06-15")
    i = int(np.searchsorted(DATES, np.datetime64("2021-06-15")))
    for hh, want in ((8, i), (11, i + 1), (16, i + 1)):
        ev = pd.DataFrame([{"kind": "buyback", "ticker": "1005.T", "day": day, "ts": day + pd.Timedelta(hours=hh), "tost": False, "n": 1}])
        r = be.build(p, topix, ev, log=lambda m: None).iloc[0]
        ret, tp = be.trade(p, topix, 5, want, want + be.HOLD - 1)
        assert r["ex_early"] == pytest.approx(ret - .2 - tp)


def test_check_gives_the_same_numbers_as_the_main_count():
    """始める日が同じ回だけを取り出すと、本計算（backtest_ideas の関数）と同じ成績になる。"""
    from stockbot import backtest_check as ck

    h, e, topix = _world(n=130, seed=2)
    h = {**h, "V": np.random.default_rng(4).lognormal(13.5, 1.0, h["V"].shape)}
    uni = pd.DataFrame({"ticker": h["tickers"]})
    span = ("2018-06-01", "2020-12-30")
    a, _ = big.months(h, e, topix, uni, span, log=lambda m: None)
    b = ck.every_day(h, e, topix, span).set_index("buy")
    for col in ("B_div", "B_high52", "B_mom", "B_all", "mix", "mix5", "mix3", "topix"):
        x = a.set_index("buy")[col]
        np.testing.assert_allclose(x.to_numpy(), b.loc[x.index, col].to_numpy(), atol=1e-6, err_msg=col)


def test_index_distributions_are_repaired(tmp_path):
    """1306.T の分配金: 10倍で入っている年を直し、無い年は仮の利回りで足す。"""
    d = np.arange("2009-01-05", "2018-12-28", dtype="datetime64[D]")
    d = d[np.isin((d.view("int64") + 3) % 7, range(5))]
    c = np.full((len(d), 1), 150.0)
    f = tmp_path / "long.npz"
    dd = np.array([f"{y}-07-10" for y in range(2013, 2019)], dtype="datetime64[D]")
    np.savez_compressed(f, dates=d.view("int64"), tickers=np.array([TOPIX_ETF]), O=c, H=c, L=c, C=c, V=c, us_dates=np.array([], dtype="int64"),
                        us_tickers=np.array([], dtype="<U1"), us_close=np.zeros((0, 0)), div_dates=dd.view("int64"), div_amounts=np.array([2.0, 2.0, 23.0, 2.7, 2.6, 3.0]))
    _, _, _, t = big.index_series(str(f), log=lambda m: None)
    got = {str(x)[:4]: round(float(a), 2) for x, a in zip(*t[TOPIX_ETF])}
    assert got["2015"] == 2.3 and got["2014"] == 2.0 and got["2009"] == got["2012"] == 2.85 and len(got) == 10

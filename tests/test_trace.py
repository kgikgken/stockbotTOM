"""ピオトロスキのやり方の確かめ（edinet.py・backtest_trace.py）。実データは使わない。"""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from stockbot import backtest_trace as bt
from stockbot import edinet as ed

HEAD = ["要素ID", "項目名", "コンテキストID", "相対年度", "連結・個別", "期間・時点", "ユニットID", "単位", "値"]
S = "SummaryOfBusinessResults"
N = "_NonConsolidatedMember"


def book(rows, cons=True, std="Japan GAAP"):
    """EDINET の CSV（ZIP）と同じ形を作る。rows は (要素ID, 項目名, コンテキスト, 値)。"""
    dei = [("jpdei_cor:SecurityCodeDEI", "証券コード", "FilingDateInstant", "10000"), ("jpdei_cor:AccountingStandardsDEI", "会計基準", "FilingDateInstant", std),
           ("jpdei_cor:WhetherConsolidatedFinancialStatementsArePreparedDEI", "連結", "FilingDateInstant", str(cons).lower()),
           ("jpcrp_cor:DescriptionOfBusinessTextBlock", "事業の内容", "FilingDateInstant", "長い文章。" * 50)]
    text = "\r\n".join("\t".join(f'"{x}"' for x in r) for r in [HEAD] + [[a, b, c, "", "", "", "", "", d] for a, b, c, d in dei + rows])
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("XBRL_TO_CSV/jpcrp030000-asr-001_E00000-000_2024-03-31_01_2024-06-25.csv", text.encode("utf-16"))
        z.writestr("XBRL_TO_CSV/jpaud-aar-cn-001_E00000-000_2024-03-31_01_2024-06-25.csv", "監査".encode("utf-16"))
    return f.getvalue()


def company(suf="", **kw):
    """9項目ぜんぶ良い会社。kw で一部を変える（当期 _0・前期 _1・前々期 _2）。"""
    x = dict(a_0=1100, a_1=1000, a_2=1000, ni_0=60, ni_1=40, cfo=90, s_0=1300, s_1=1200, gp_0=420, gp_1=360, ca_0=600, ca_1=500, cl_0=300, cl_1=300,
             ltd_0=100, ltd_1=150, na=800, nci=50, bps=75, shares=10, issue=None, op_0=100, op_1=80, liab=300)
    x.update(kw)
    y = ("CurrentYear", "Prior1Year", "Prior2Year")
    r = [(f"jpcrp_cor:TotalAssets{S}", "総資産額、経営指標等", f"{y[t]}Instant{suf}", x[f"a_{t}"]) for t in range(3)]
    for t in range(2):
        r += [(f"jpcrp_cor:NetSales{S}", "売上高、経営指標等", f"{y[t]}Duration{suf}", x[f"s_{t}"]),
              ("jppfs_cor:ProfitLossAttributableToOwnersOfParent" if not suf else "jppfs_cor:ProfitLoss", "純利益", f"{y[t]}Duration{suf}", x[f"ni_{t}"]),
              ("jppfs_cor:OperatingIncome", "営業利益", f"{y[t]}Duration{suf}", x[f"op_{t}"]),
              ("jppfs_cor:CurrentAssets", "流動資産", f"{y[t]}Instant{suf}", x[f"ca_{t}"]), ("jppfs_cor:CurrentLiabilities", "流動負債", f"{y[t]}Instant{suf}", x[f"cl_{t}"])]
        if x[f"gp_{t}"] is not None:
            r.append(("jppfs_cor:GrossProfit", "売上総利益又は売上総損失（△）", f"{y[t]}Duration{suf}", x[f"gp_{t}"]))
        if x[f"ltd_{t}"]:
            r += [("jppfs_cor:LongTermLoansPayable", "長期借入金", f"{y[t]}Instant{suf}", x[f"ltd_{t}"] - 20), ("jppfs_cor:BondsPayable", "社債", f"{y[t]}Instant{suf}", 20)]
    r += [("jppfs_cor:NetCashProvidedByUsedInOperatingActivities", "営業活動によるキャッシュ・フロー", f"CurrentYearDuration{suf}", x["cfo"]),
          ("jppfs_cor:NetAssets", "純資産", f"CurrentYearInstant{suf}", x["na"]), ("jppfs_cor:NonControllingInterests", "非支配株主持分", f"CurrentYearInstant{suf}", x["nci"]),
          (f"jpcrp_cor:NetAssetsPerShare{S}", "１株当たり純資産額、経営指標等", f"CurrentYearInstant{suf}", x["bps"]),
          ("jppfs_cor:Liabilities", "負債", f"CurrentYearInstant{suf}", x["liab"]),
          (f"jpcrp_cor:TotalNumberOfIssuedShares{S}", "発行済株式総数（普通株式）、経営指標等", f"CurrentYearInstant{N}", x["shares"])]
    if x["issue"]:
        r.append(x["issue"])
    return [(a, b, c, str(d)) for a, b, c, d in r]


def score(rows, **kw):
    return ed.fscore(ed.fields(ed.rows_from_zip(book(rows, **kw))))


def test_all_nine_items_of_a_good_company():
    d = ed.fields(ed.rows_from_zip(book(company())))
    assert (d["a0"], d["a1"], d["a2"], d["ni0"], d["cfo0"], d["s0"], d["gp1"], d["ltd0"], d["ltd1"]) == (1100, 1000, 1000, 60, 90, 1300, 360, 100, 150)
    assert d["eq0"] == 750 and d["bps0"] == 75 and d["shares"] == 10 and d["liab0"] == 300
    assert ed.fscore(d)["f"] == 9


@pytest.mark.parametrize("item,kw", [
    ("f5", dict(ltd_0=200)), ("f5", dict(ltd_0=0, ltd_1=0)), ("f6", dict(ca_0=490)), ("f8", dict(gp_0=380)), ("f9", dict(s_0=1100, gp_0=400)),
    ("f4", dict(cfo=50)), ("f3", dict(ni_1=70)),
    ("f7", dict(issue=("jppfs_cor:ProceedsFromIssuanceOfCommonStock", "株式の発行による収入、財務活動によるキャッシュ・フロー", "CurrentYearDuration", 30)))])
def test_each_item_turns_off_alone(item, kw):
    f = score(company(**kw))
    assert f[item] == 0 and f["f"] == 8


def test_payments_from_minority_holders_are_not_a_share_issue():
    for lab in ("非支配株主からの払込みによる収入", "子会社の株式の発行による収入", "優先株式の発行による収入"):
        assert score(company(issue=("x:Y", lab, "CurrentYearDuration", 30)))["f7"] == 1


def test_loss_makes_first_item_zero_and_missing_numbers_give_no_score():
    f = score(company(ni_0=-10, ni_1=-20, cfo=5))
    assert (f["f1"], f["f2"], f["f3"], f["f4"]) == (0, 1, 1, 1)
    assert score([r for r in company() if "CurrentLiabilities" not in r[0]])["f"] is None


def test_operating_margin_stands_in_for_gross_margin():
    assert score(company(gp_0=None, gp_1=None))["f8"] == 1                 # 100/1300 > 80/1200
    assert score(company(gp_0=None, gp_1=None, op_0=70))["f8"] == 0


def test_company_without_consolidated_books():
    d = ed.fields(ed.rows_from_zip(book(company(suf=N), cons=False)))
    assert d["a2"] == 1000 and d["ni0"] == 60 and ed.fscore(d)["f"] == 9


def test_ifrs_company():
    y = ("CurrentYear", "Prior1Year", "Prior2Year")
    r = [(f"jpcrp_cor:TotalAssetsIFRS{S}", "資産合計（IFRS）、経営指標等", f"{y[t]}Instant", v) for t, v in enumerate((1100, 1000, 900))]
    for t, (s, ni, gp, ca, cl, nd) in enumerate(((1300, 60, 420, 600, 300, 90), (1200, 50, 360, 500, 300, 100))):
        r += [(f"jpcrp_cor:RevenueIFRS{S}", "売上収益（IFRS）、経営指標等", f"{y[t]}Duration", s), ("jpigp_cor:ProfitLossAttributableToOwnersOfParentIFRS", "親会社の所有者", f"{y[t]}Duration", ni),
              ("jpigp_cor:GrossProfitIFRS", "売上総利益（IFRS）", f"{y[t]}Duration", gp), ("jpigp_cor:CurrentAssetsIFRS", "流動資産（IFRS）", f"{y[t]}Instant", ca),
              ("jpigp_cor:TotalCurrentLiabilitiesIFRS", "流動負債（IFRS）", f"{y[t]}Instant", cl), ("jpigp_cor:BondsAndBorrowingsNCLIFRS", "社債及び借入金、非流動負債（IFRS）", f"{y[t]}Instant", nd)]
    r += [("jpigp_cor:NetCashProvidedByUsedInOperatingActivitiesIFRS", "営業CF", "CurrentYearDuration", 90), ("jpigp_cor:BondsAndBorrowingsCLIFRS", "社債及び借入金、流動負債（IFRS）", "CurrentYearInstant", 40),
          ("jpigp_cor:EquityAttributableToOwnersOfParentIFRS", "親会社の所有者に帰属する持分", "CurrentYearInstant", 700),
          (f"jpcrp_cor:EquityAttributableToOwnersOfParentPerShareIFRS{S}", "１株当たり親会社所有者帰属持分（IFRS）、経営指標等", "CurrentYearInstant", 70)]
    d = ed.fields(ed.rows_from_zip(book([(a, b, c, str(v)) for a, b, c, v in r], std="IFRS")))
    assert d["eq0"] == 700 and d["bps0"] == 70 and d["ltd0"] == 90 and d["debt0"] == 130
    f = ed.fscore(d)
    assert f["f"] == 8 and f["f9"] == 0                                    # 1300/1000 < 1200/900


def test_the_key_never_appears_in_errors():
    import requests

    class Bad:
        def get(self, url, params, timeout):
            raise requests.ConnectionError(f"failed {url}?Subscription-Key={params['Subscription-Key']}")
    c = ed.Client("SECRET123", session=Bad(), sleep=lambda s: None)
    with pytest.raises(ed.EdinetError) as e:
        c.listing("2024-06-25")
    assert "SECRET123" not in str(e.value)

    class Refused:
        def get(self, url, params, timeout):
            r = requests.Response()
            r.status_code, r._content = 200, b'{"StatusCode": 401,"message": "Access denied due to invalid subscription key."}'
            return r
    with pytest.raises(ed.EdinetError, match="断られた"):
        ed.Client("SECRET123", session=Refused(), sleep=lambda s: None).listing("2024-06-25")
    with pytest.raises(ed.EdinetError):
        ed.Client("")


def test_only_annual_reports_of_listed_companies():
    ok = {"docID": "S1", "secCode": "72030", "ordinanceCode": "010", "formCode": "030000", "docTypeCode": "120", "periodStart": "2023-04-01", "periodEnd": "2024-03-31",
          "submitDateTime": "2024-06-25 15:00", "withdrawalStatus": "0", "csvFlag": "1"}
    bad = [{**ok, "docTypeCode": "130", "formCode": "030001"}, {**ok, "secCode": None}, {**ok, "withdrawalStatus": "1"}, {**ok, "csvFlag": "0"}, {**ok, "formCode": "043000"}]
    got = ed.annual([ok, *bad, {**ok, "docID": "S2", "secCode": "130A0"}])
    assert [(g["doc"], g["ticker"], g["submitted"]) for g in got] == [("S1", "7203.T", "2024-06-25"), ("S2", "130A.T", "2024-06-25")]


# ---------------- 株価と成績 ----------------

def days(a="2016-06-01", b="2026-01-30"):
    return pd.bdate_range(a, b).values.astype("datetime64[D]")


def market(price, acts=(), vol=1e6, topix=None, opens=None):
    d = days()
    c = np.column_stack([np.broadcast_to(p, len(d)).astype(float) for p in price])
    px = {"dates": d, "tickers": [f"{1000 + j}.T" for j in range(c.shape[1])], "O": c if opens is None else opens, "C": c, "V": np.full(c.shape, float(vol)),
          "act_kind": np.array([a[0] for a in acts], dtype="<U5"), "act_ticker": np.array([a[1] for a in acts], dtype="<U8"),
          "act_date": np.array([a[2] for a in acts], dtype="datetime64[D]"), "act_value": np.array([a[3] for a in acts], dtype=float)}
    t = np.full(len(d), 100.0) if topix is None else topix
    return bt.Market(px, (d, t, t, {bt.TOPIX_ETF: (np.array([], dtype="datetime64[D]"), np.array([]))}))


def test_month_edges_dividends_and_splits():
    d = days()
    mk = market([100.0, 200.0], [("div", "1000.T", "2018-03-28", 5.0), ("div", "1000.T", "2018-04-02", 7.0), ("div", "1000.T", "2018-04-03", 1.0),
                                 ("div", "1001.T", "2018-05-10", 150.0), ("split", "1001.T", "2020-10-01", 5.0), ("split", "1001.T", "2026-09-29", 2.0)])
    i = mk.index[bt.ym(2018, 3)]
    assert str(mk.dates[mk.first[i + 1]]) == "2018-04-02"
    assert mk.DIV[i, 0] == 12.0 and mk.DIV[i + 1, 0] == 1.0                 # 4/2 の寄りで売る人は、4/2 権利落ちの配当を受け取る
    assert mk.DIV[:, 1].sum() == 0                                          # 株価の半分を超える配当は捨てる
    assert mk.split_after("1001.T", "2020-03-31") == 10.0 and mk.split_after("1001.T", "2020-10-01") == 2.0
    assert mk.split_after("1000.T", "2020-03-31") == 1.0 and mk.close_at("1001.T", "2018-03-31") == 200.0
    assert mk.turn[i, 0] == 1e8 and len(d) == len(mk.dates)


def test_portfolio_return_by_hand():
    d = days()
    up = np.where(d >= np.datetime64("2018-09-03"), 110.0, 100.0)           # 9月の最初の日に +10%
    mk = market([up, 100.0], [("div", "1001.T", "2018-08-20", 2.0)])
    b = bt.ym(2018, 8)
    r, n = bt.simulate(["1000.T", "1001.T"], [b, b], mk, cost=0.0)
    i = mk.index[b]
    assert r[i] == pytest.approx((1.10 + 1.02) / 2 - 1) and r[i + 1] == pytest.approx(0) and n[i] == n[i + 11] == 2 and n[i + 12] == 0
    c, _ = bt.simulate(["1000.T"], [b], mk, cost=0.002)
    assert np.prod(1 + c[i:i + 12]) == pytest.approx(1.10 * 0.999 ** 2)
    assert bt.each(["1000.T"], [b], mk, cost=0.002)[0] == pytest.approx((1.10 * 0.998 - 1) * 100)


def listing(mk, fy="2018-03-31", sub="2018-06-25", **kw):
    return pd.DataFrame([{"doc": f"D{j}", "ticker": t, "fy_start": "2017-04-01", "fy_end": fy, "submitted": sub, **kw} for j, t in enumerate(mk.tickers)])


def uni(mk, sector="機械"):
    return pd.DataFrame({"ticker": mk.tickers, "sector": sector})


def test_which_reports_are_looked_at():
    mk = market([100.0, 1.0], vol=1e6)                                       # 1001.T は売買代金が足りない
    t = bt.targets(listing(mk), mk, uni(mk), log=lambda m: None)
    assert t.ticker.tolist() == ["1000.T"] and t.buy.tolist() == [bt.ym(2018, 8)]
    for l, u in ((listing(mk, sub="2018-08-01"), uni(mk)), (listing(mk), uni(mk, "銀行業")), (listing(mk).assign(fy_start="2017-07-01"), uni(mk))):
        assert len(bt.targets(l, mk, u, log=lambda m: None)) == 0


def test_cheapness_uses_only_the_past_twelve_months():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"buy": np.repeat(np.arange(24100, 24124), 20), "bm": rng.uniform(0.2, 2, 480)})
    a = bt.cheap(df)
    later = df.assign(bm=np.where(df.buy > 24112, 99.0, df.bm))
    assert (bt.cheap(later)[df.buy <= 24112] == a[df.buy <= 24112]).all() and 0.1 < a.mean() < 0.3


def world(edge, seed=0, n=120):
    """n 社×9年。点数の高い割安株だけ、月 edge（%）よけいに上がる世界。"""
    rng = np.random.default_rng(seed)
    d = days()
    mon = np.array([bt.ym_of(x) for x in d])
    tx = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, len(d))))
    eq = rng.uniform(300, 3000, n)
    good = {}
    lr = rng.normal(-0.004 ** 2 / 2, 0.004, (len(d), n)) + np.diff(np.log(tx), prepend=np.log(100))[:, None]   # 平均では TOPIX と同じ
    for y in range(2017, 2026):
        good[y] = rng.random(n) < 0.5
        hold = (mon >= bt.ym(y, 8)) & (mon < bt.ym(y + 1, 8))
        lr[np.ix_(hold, good[y])] += edge / 100 / 21
    c = 100 * np.exp(np.cumsum(lr, axis=0))
    mk = market(list(c.T), topix=tx)
    tg, docs = [], {}
    for y in good:
        for j in range(n):
            k = f"{y}-{j}"
            tg.append({"doc": k, "ticker": mk.tickers[j], "sector": "機械", "fy_end": f"{y}-03-31", "submitted": f"{y}-06-25", "buy": bt.ym(y, 8)})
            kw = {} if good[y][j] else dict(ltd_0=300, ca_0=100, gp_0=200, ni_1=90, s_0=900)
            docs[k] = ed.fields([(a.split(":")[-1], b, x, v) for a, b, x, v in company(na=eq[j] + 50, bps=eq[j] / 10, shares=10.0, **kw)]
                                + [("WhetherConsolidatedFinancialStatementsArePreparedDEI", "", "FilingDateInstant", "true"), ("AccountingStandardsDEI", "", "FilingDateInstant", "Japan GAAP")])
    return pd.DataFrame(tg), docs, mk


def test_planted_edge_is_found_and_absent_edge_is_not(tmp_path):
    out = []
    for edge in (1.5, 0.0):
        tg, docs, mk = world(edge)
        df = bt.table(tg, docs, mk)
        assert df.read.all() and set(df.f) == {9.0, 4.0}
        v = bt.run(df, mk, tmp_path / str(edge), log=lambda m: None)
        out.append(v["level"])
        s = pd.read_csv(tmp_path / str(edge) / "trace_summary.csv").set_index("what")
        assert s.loc["ピオトロスキ（割安×8点以上）", "months"] == 102 and s.loc["ピオトロスキ（割安×8点以上）", "years"] == 8
    assert out[0] == "合格" and out[1] != "合格"


def test_future_prices_do_not_change_the_picks():
    tg, docs, mk = world(0.0, seed=3, n=60)
    a = bt.table(tg, docs, mk)
    k = mk.first[mk.index[bt.ym(2021, 8)]]
    mk.C[k:], mk.CF[k:] = mk.C[k:] * 3, mk.CF[k:] * 3
    b = bt.table(tg, docs, mk)
    old = (a.buy <= bt.ym(2021, 8)).to_numpy()
    assert np.allclose(a.bm[old], b.bm[old]) and (bt.cheap(a)[old] == bt.cheap(b)[old]).all() and np.allclose(a.mc_now[old], b.mc_now[old])


def test_shares_are_taken_from_the_issued_count_when_only_bps_was_restated():
    mk = market([100.0])
    tg = pd.DataFrame([{"doc": "a", "ticker": "1000.T", "sector": "機械", "fy_end": "2018-03-31", "submitted": "2018-06-25", "buy": bt.ym(2018, 8)}])
    f = ed.fields(ed.rows_from_zip(book(company(bps=15, shares=10))))          # 後の1対5の分割で、1株の数字だけ直してある
    assert bt.table(tg, {"a": f}, mk).n[0] == 10 and bt.table(tg, {"a": {**f, "bps0": 75}}, mk).n[0] == 10
    assert bt.table(tg, {"a": {**f, "bps0": 80}}, mk).n[0] == pytest.approx(750 / 80)


def test_docs_continue_where_they_stopped(tmp_path):
    calls = []

    class Fake:
        def rows(self, doc):
            calls.append(doc)
            if doc == "D2":
                raise ed.EdinetError("HTTP 404")
            return ed.rows_from_zip(book(company()))
    t, p = tmp_path / "t.csv", tmp_path / "docs-0.csv.gz"
    pd.DataFrame({"doc": ["D0", "D1", "D2", "D3"]}).to_csv(t, index=False)
    assert bt.download_docs(str(t), str(p), 0, 1, log=lambda m: None, cl=Fake()) == 1
    assert bt.download_docs(str(t), str(p), 0, 1, log=lambda m: None, cl=Fake()) == 1
    assert calls == ["D0", "D1", "D2", "D3", "D2"]
    got = bt.load_docs(str(tmp_path))
    assert set(got) == {"D0", "D1", "D3"} and got["D3"]["a0"] == 1100


def test_list_keeps_going_when_one_day_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "LIST_SPAN", ("2024-06-24", "2024-06-26"))

    class Fake:
        def listing(self, day):
            if day.endswith("25"):
                raise ed.EdinetError("HTTP 500")
            return [{"docID": day, "secCode": "72030", "ordinanceCode": "010", "formCode": "030000", "docTypeCode": "120", "periodStart": "2023-04-01",
                     "periodEnd": "2024-03-31", "submitDateTime": day + " 15:00", "withdrawalStatus": "0", "csvFlag": "1"}]
    bt.download_list(str(tmp_path / "l.csv.gz"), log=lambda m: None, cl=Fake())
    assert pd.read_csv(tmp_path / "l.csv.gz").doc.tolist() == ["2024-06-24", "2024-06-26"]


def test_reference_rules_by_hand():
    """参考の人たち: グリーンブラットは2つの順位の合計、グレアムは（流動資産−負債）×2/3。"""
    mk = market([100.0] * 4, vol=1e9)
    b = bt.ym(2018, 8)
    df = pd.DataFrame({"ticker": mk.tickers, "buy": b, "op0": [20e9, 10e9, 30e9, 1e9], "ca0": 50e9, "cl0": 30e9, "ppe0": 80e9, "debt0": 0.0, "cash0": 10e9,
                       "unit": [1e9, 1e9, 4e9, 1e6]})
    g = bt.magic(df, mk)
    g = g[g.buy == b]                                                       # 1003 は時価総額が1億円で外れる
    assert g.ticker.tolist()[0] == "1000.T" and set(g.ticker) == {"1000.T", "1001.T", "1002.T"}
    assert bt.slots(g, "rank", mk, 100, 2).ticker.tolist() == g.ticker.tolist()[:2]


def test_check_report_runs_without_touching_returns(capsys):
    tg, docs, mk = world(0.0, seed=5, n=60)
    bt.check(bt.table(tg, docs, mk))
    got = capsys.readouterr().out
    assert "9項目の1の割合" in got and "点数の分布" in got and "TOPIX" not in got


def test_pilot_prints_numbers(capsys):
    class Fake:
        def listing(self, day):
            return [{"docID": "S1", "secCode": "79740", "ordinanceCode": "010", "formCode": "030000", "docTypeCode": "120", "periodStart": "2020-04-01", "periodEnd": "2021-03-31",
                     "submitDateTime": day, "withdrawalStatus": "0", "csvFlag": "1"}]

        def rows(self, doc):
            return ed.rows_from_zip(book(company()))
    bt.pilot(cl=Fake(), days=("2021-06-24",))
    assert "7974.T" in capsys.readouterr().out


def test_plan_numbers_match_the_code():
    plan = open("docs/trace_plan_2027-01-01.md", encoding="utf-8").read()
    for word in ("上位20%", "3,000万円", "8点以上", "年 **+2% 以上**", "5年以上", "2.0 以上", "2017-08〜2026-01", "ラグ3"):
        assert word in plan
    assert (bt.VALUE_TOP, bt.LIQUID, bt.F_MIN, bt.EDGE_MIN, bt.YEARS_MIN, bt.T_PASS, bt.NW, bt.COST, bt.BUY_AFTER, bt.HOLD) == (0.2, 3e7, 8, 2.0, 5, 2.0, 3, 0.002, 5, 12)
    assert json.dumps(bt.START) == "[2017, 8]" and bt.END == (2026, 1) and bt.SPLIT == (2021, 11)

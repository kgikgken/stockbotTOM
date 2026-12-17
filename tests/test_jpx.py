"""JPX の上場銘柄一覧・決算発表予定日の読み取りと、参照データの更新（ネットワークは使わない）。"""
import io
from datetime import date

import pandas as pd
import pytest

from stockbot import jpx, references
from stockbot.config import CFG

LISTED = pd.DataFrame({
    "日付": [20261130] * 7,
    "コード": ["1301", "130A", "1305", "8951", "2934", "7203", "99999"],
    "銘柄名": ["極洋", "Ｖｅｒｉｔａｓ", "ｉＦｒｅｅＥＴＦ", "日本ビルファンド", "ＰＲＯ銘柄", "トヨタ自動車", "優先株"],
    "市場・商品区分": ["プライム（内国株式）", "グロース（内国株式）", "ETF・ETN", "REIT・ベンチャーファンド・カントリーファンド・インフラファンド",
                  "PRO Market", "プライム（内国株式）", "スタンダード（内国株式）"],
    "33業種コード": ["50", "3250", "-", "-", "-", "3700", "-"],
    "33業種区分": ["水産・農林業", "医薬品", "-", "-", "-", "輸送用機器", "-"],
    "17業種コード": ["1", "5", "-", "-", "-", "6", "-"],
    "17業種区分": ["食品", "医薬品", "-", "-", "-", "自動車・輸送機", "-"],
    "規模コード": ["7", "-", "-", "-", "-", "1", "-"],
    "規模区分": ["TOPIX Small 2", "-", "-", "-", "-", "TOPIX Core30", "-"],
})


def test_universe_keeps_only_stocks_on_the_three_markets():
    u = jpx.universe_from_listed(LISTED)
    assert list(u.columns) == ["ticker", "name", "sector", "industry_big", "market"]
    assert list(u["ticker"]) == ["1301.T", "130A.T", "7203.T"]
    assert list(u["market"]) == ["Prime", "Growth", "Prime"]
    assert u.set_index("ticker").loc["7203.T", "industry_big"] == "自動車・輸送機"


def test_fetch_universe_follows_the_link_on_the_page():
    buf = io.BytesIO()
    LISTED.to_excel(buf, index=False)
    files = {
        jpx.LISTED_PAGE: b'<a href="/markets/statistics-equities/misc/new-att/data_j.xlsx"><img alt="Excel"></a>',
        "https://www.jpx.co.jp/markets/statistics-equities/misc/new-att/data_j.xlsx": buf.getvalue(),
    }
    seen = []

    def get(url):
        seen.append(url)
        if url not in files:
            raise RuntimeError("404")
        return files[url]

    u = jpx.fetch_universe(get=get, log=lambda m: None)
    assert len(u) == 3 and seen == list(files)


def test_fetch_universe_falls_back_to_the_known_urls():
    buf = io.BytesIO()
    LISTED.to_excel(buf, index=False)

    def get(url):
        if url == jpx.LISTED_URLS[1]:
            return buf.getvalue()
        raise RuntimeError("404")

    assert len(jpx.fetch_universe(get=get, log=lambda m: None)) == 3
    with pytest.raises(ValueError):
        jpx.fetch_universe(get=lambda url: (_ for _ in ()).throw(RuntimeError("down")), log=lambda m: None)


def _earnings_xlsx(rows):
    buf = io.BytesIO()
    head = [["決算発表予定日（2026年11月期末）", None, None], [None, None, None], ["決算発表予定日", "コード", "会社名"]]
    pd.DataFrame(head + rows).to_excel(buf, index=False, header=False)
    return buf.getvalue()


def test_earnings_from_xlsx_finds_the_header_row():
    x = _earnings_xlsx([["2026/12/24", 2391, "プラネット"], ["未定", 1111, "未定の会社"], ["2027/01/09", "130A", "Ｘ"]])
    df = jpx.earnings_from_xlsx(x)
    assert df.to_dict("records") == [
        {"code": "2391", "date": "2026-12-24", "name": "プラネット"},
        {"code": "130A", "date": "2027-01-09", "name": "Ｘ"},
    ]


def test_fetch_earnings_follows_every_excel_link():
    html = b'<a href="/listing/a.xlsx">11</a><a href="https://www.jpx.co.jp/listing/b.xlsx">12</a>'
    files = {
        jpx.EARNINGS_URL: html,
        "https://www.jpx.co.jp/listing/a.xlsx": _earnings_xlsx([["2026/12/24", 2391, "A"]]),
        "https://www.jpx.co.jp/listing/b.xlsx": _earnings_xlsx([["2027/01/14", 7203, "B"], ["2026/12/24", 2391, "A"]]),
    }
    df = jpx.fetch_earnings(get=lambda url: files[url])
    assert df[["code", "date"]].values.tolist() == [["2391", "2026-12-24"], ["7203", "2027-01-14"]]


def test_merge_earnings_keeps_recent_past_and_drops_old():
    old = pd.DataFrame({"code": ["1", "2", "3"], "date": ["2026-10-01", "2026-12-10", "2027-01-20"], "name": "x"})
    new = pd.DataFrame({"code": ["4", "3"], "date": ["2027-01-10", "2027-01-20"], "name": "y"})
    df = jpx.merge_earnings(old, new, keep_from="2026-11-17")
    assert df[["code", "date"]].values.tolist() == [["2", "2026-12-10"], ["4", "2027-01-10"], ["3", "2027-01-20"]]


@pytest.fixture
def tmp_refs(tmp_path, monkeypatch):
    uni = tmp_path / "universe.csv"
    pd.DataFrame({"ticker": ["1301.T", "9999.T"], "name": ["a", "b"], "sector": ["s", "s"],
                  "industry_big": ["i", "i"], "market": ["Prime", "Prime"]}).to_csv(uni, index=False)
    monkeypatch.setitem(CFG["paths"], "universe", str(uni))
    monkeypatch.setitem(CFG["paths"], "earnings", str(tmp_path / "earnings.csv"))
    monkeypatch.setattr(references, "META", tmp_path / "updated.json")
    monkeypatch.setattr(references, "UNIVERSE_MIN_ROWS", 2)
    return tmp_path


def test_refresh_updates_the_universe_weekly_and_earnings_every_time(tmp_refs):
    big = jpx.universe_from_listed(LISTED)
    earn = pd.DataFrame({"code": ["7203"], "date": ["2027-01-14"], "name": ["トヨタ"]})
    out = references.refresh(date(2026, 12, 17), fetch_universe=lambda: big, fetch_earnings=lambda: earn)
    assert out["universe"].startswith("更新 3 銘柄（追加 2・削除 1）")
    assert len(pd.read_csv(tmp_refs / "universe.csv")) == 3
    assert len(pd.read_csv(tmp_refs / "earnings.csv")) == 1

    def boom():
        raise RuntimeError("down")

    out = references.refresh(date(2026, 12, 20), fetch_universe=boom, fetch_earnings=boom)
    assert out["universe"] == "前回 2026-12-17 に更新済み"
    assert out["earnings"].startswith("取得に失敗したので前のまま")
    out = references.refresh(date(2026, 12, 24), fetch_universe=boom, fetch_earnings=lambda: earn)
    assert out["universe"].startswith("取得に失敗したので前のまま")
    assert len(pd.read_csv(tmp_refs / "universe.csv")) == 3     # 前のファイルのまま


def test_data_loads_the_new_earnings_file(tmp_refs):
    from stockbot import data
    pd.DataFrame({"code": ["7203", "130A"], "date": ["2027-01-14", "bad"], "name": ["x", "y"]}).to_csv(
        tmp_refs / "earnings.csv", index=False)
    e = data.load_earnings()
    assert e["ticker"].tolist() == ["7203.T"] and str(e["earnings_date"].iloc[0]) == "2027-01-14"

"""JPX の公開データ: 上場銘柄一覧（銘柄リストの元）と決算発表予定日。

どちらも GitHub Actions の中で取る（このリポジトリの作業環境からは JPX に届かない）。取れなかったときは
例外を投げず、前のファイルをそのまま使う。2026-12 以前の版（src/stockbot/data/jpx_lists.py）から移した。
"""
from __future__ import annotations

import io
import re
from typing import Callable, Optional

import pandas as pd
import requests

# 東証上場銘柄一覧（毎月第3営業日に前月末の分に差し替わる）。2026-12 時点で .xls から .xlsx に変わっていたので、
# リンクはページから拾い、見つからなければ既知の URL を順に試す
LISTED_PAGE = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
LISTED_URLS = (
    "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx",
    "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls",
)
EARNINGS_URL = "https://www.jpx.co.jp/listing/event-schedules/financial-announcement/index.html"
HOST = "https://www.jpx.co.jp"
UA = {"User-Agent": "stockbotTOM/1.0"}

Getter = Callable[[str], bytes]

# 市場・商品区分 → 銘柄リストの market 列（この3つの株式だけ使う。ETF・REIT・PRO Market などは外す）
MARKETS = {"プライム": "Prime", "スタンダード": "Standard", "グロース": "Growth"}
UNIVERSE_COLS = ["ticker", "name", "sector", "industry_big", "market"]
EARNINGS_COLS = ["code", "date", "name"]

_XLSX_HREF_RE = re.compile(r'href="([^"]+\.xlsx)"')
_LISTED_HREF_RE = re.compile(r'href="([^"]*data_j\.xlsx?)"')


def _get(url: str, timeout: int = 60) -> bytes:
    r = requests.get(url, timeout=timeout, headers=UA)
    r.raise_for_status()
    return r.content


def _fmt_code(v: object) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip().upper()


# ==========================================
# 上場銘柄一覧 → 銘柄リスト
# ==========================================

def universe_from_listed(raw: pd.DataFrame) -> pd.DataFrame:
    """data_j.xls の表を銘柄リスト（ticker,name,sector,industry_big,market）にする。

    sector は33業種区分、industry_big は17業種区分（2025-11 版の universe_jpx.csv と同じ列）。
    プライム・スタンダード・グロースの株式（内国・外国）で、コードが4文字のものだけ残す。
    """
    df = raw.rename(columns={
        "コード": "code", "銘柄名": "name", "市場・商品区分": "segment",
        "33業種区分": "sector", "17業種区分": "industry_big",
    })
    need = {"code", "name", "segment", "sector", "industry_big"}
    if not need.issubset(df.columns):
        raise ValueError(f"上場銘柄一覧の列が想定と違う: {list(raw.columns)}")
    df["code"] = df["code"].map(_fmt_code)
    seg = df["segment"].astype(str)
    df["market"] = ""
    for jp, en in MARKETS.items():
        df.loc[seg.str.startswith(jp) & seg.str.contains("株式"), "market"] = en
    df = df[(df["market"] != "") & (df["code"].str.len() == 4)].copy()
    df["ticker"] = df["code"] + ".T"
    for c in ("name", "sector", "industry_big"):
        df[c] = df[c].astype(str).str.strip()
    df = df[UNIVERSE_COLS].drop_duplicates(subset=["ticker"])
    return df.sort_values("ticker").reset_index(drop=True)


def listed_urls(get: Getter) -> list[str]:
    """上場銘柄一覧の Excel の URL の候補（ページのリンクを先に）。"""
    urls: list[str] = []
    try:
        html = get(LISTED_PAGE).decode("utf-8", errors="replace")
        for href in _LISTED_HREF_RE.findall(html):
            urls.append(href if href.startswith("http") else HOST + href)
    except Exception:
        pass
    return urls + [u for u in LISTED_URLS if u not in urls]


def fetch_universe(get: Optional[Getter] = None, log=print) -> pd.DataFrame:
    g = get or _get
    last_error: Exception | None = None
    for url in listed_urls(g):
        try:
            raw = pd.read_excel(io.BytesIO(g(url)), dtype={"コード": str})
            return universe_from_listed(raw)
        except Exception as e:
            last_error = e
            log(f"jpx: {url} を読めなかった: {e!r}"[:200])
    raise ValueError(f"上場銘柄一覧を取れなかった: {last_error!r}")


# ==========================================
# 決算発表予定日
# ==========================================

def earnings_from_xlsx(content: bytes) -> pd.DataFrame:
    """決算発表予定日の xlsx（先頭は見出し行。1列目が日付、2列目がコード、3列目が会社名）。

    見出し行の位置は固定せず、2列目に「コード」が出る行を探す。
    """
    try:
        raw = pd.read_excel(io.BytesIO(content), sheet_name=0, header=None)
    except Exception:
        return pd.DataFrame(columns=EARNINGS_COLS)
    if raw.shape[1] < 3:
        return pd.DataFrame(columns=EARNINGS_COLS)
    header_row = None
    for i in range(min(20, len(raw))):
        if "コード" in str(raw.iat[i, 1]):
            header_row = i
            break
    if header_row is None:
        return pd.DataFrame(columns=EARNINGS_COLS)
    data = raw.iloc[header_row + 1:, [0, 1, 2]].copy()
    data.columns = ["date", "code", "name"]
    data["code"] = data["code"].map(_fmt_code)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"])
    data = data[data["code"] != ""]
    data["date"] = data["date"].dt.strftime("%Y-%m-%d")
    data["name"] = data["name"].astype(str).str.strip()
    return data[EARNINGS_COLS]


def fetch_earnings(get: Optional[Getter] = None, log=print) -> pd.DataFrame:
    """決算発表予定日のページに載っている Excel を全部取ってまとめる。

    ページには直近1〜2か月分（期末の月ごと）しか載らない。リンクの URL は毎回変わるのでページから拾う。
    """
    g = get or _get
    html = g(EARNINGS_URL).decode("utf-8", errors="replace")
    hrefs = sorted(set(_XLSX_HREF_RE.findall(html)))
    if not hrefs:
        raise ValueError("決算発表予定日のページに Excel のリンクが無い（ページの形が変わった？）")
    frames = []
    for href in hrefs:
        url = href if href.startswith("http") else HOST + href
        try:
            t = earnings_from_xlsx(g(url))
            if len(t):
                frames.append(t)
        except Exception as e:
            log(f"jpx: {url} を取れなかった: {e!r}")
    if not frames:
        raise ValueError("決算発表予定日の Excel を1つも読めなかった")
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["code", "date"]).sort_values(["date", "code"]).reset_index(drop=True)


def merge_earnings(old: pd.DataFrame, new: pd.DataFrame, keep_from: str) -> pd.DataFrame:
    """前の予定と新しい予定をまとめる。keep_from（YYYY-MM-DD）より前の日付は捨てる。

    発表が終わった日付もしばらく残す（発表の直後の数日も除外するため）。予定が変わった会社は
    古い日付も残るので、その前後も除外される（数日多く外れるだけなので、そのままにする）。
    """
    parts = [d[EARNINGS_COLS] for d in (old, new) if d is not None and len(d)]
    if not parts:
        return pd.DataFrame(columns=EARNINGS_COLS)
    df = pd.concat(parts, ignore_index=True).astype(str)
    df = df[df["date"] >= keep_from]
    return df.drop_duplicates(subset=["code", "date"]).sort_values(["date", "code"]).reset_index(drop=True)

"""会社の発表（自社株買い・増配）の後を買う選び方を、過去で確かめる。ルールは docs/verify_plan_2027-01-01.md
（結果を見る前に決めたもの）。

GitHub Actions の中で動かす（.github/workflows/verify_two.yml）:
    python -m stockbot.backtest_events list EVENTS.csv.gz            … 適時開示の一覧（題名だけ）を集める
    python -m stockbot.backtest_events titles EVENTS.csv.gz          … 題名の分け方を見る（成績は計算しない）
    python -m stockbot.backtest_events run HIST.npz EXTRA.npz EVENTS.csv.gz OUTDIR

一覧は TDnet の非公式 WEB-API（webapi.yanoshin.jp。無料・登録なし）。四半期ごとに言葉で絞って取り、間を空ける。
開示の本文（PDF）は古いものが残っていないので、買う枠の大きさは分からない。一覧そのものはリポジトリに置かない。
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import TOPIX_ETF, drop_holidays, load
from .backtest_factors import COST, JUMP
from .backtest_ideas import dividend_table, load_extra, paid
from .backtest_ideas2 import load_long, nw_t, topix_series
from .screen import MIN_AVG_TURNOVER

API = "https://webapi.yanoshin.jp/webapi/tdnet/list/"
WORDS = ("自己株式", "増配", "復配", "上方修正")
LIST_SPAN = ("2018-01-01", "2025-12-31")
SPAN = ("2018-01-01", "2025-12-30")     # 買う日〜売る日
HALF = "2022"
HOLD = 30                                # 買った日を1日目として30営業日目の引けで売る
RET_N = 60                               # 発表の前の値動き（営業日）
TOP = 2 / 3                              # 対象の全銘柄の中で、点数が上位3分の1
NW = 2                                   # 30営業日は月をまたいで重なるので、月の平均の t 値はラグ2
LATE_CLOSE = np.datetime64("2024-11-05") # この日から引けが 15:30
T_PASS, T_HOPE, MIN_EDGE = 3.0, 2.0, 0.5


# ==========================================
# 一覧を集める（Actions の中で）
# ==========================================

def _get(key: str, word: str, log=print) -> list[dict]:
    url = API + key + ".json2?" + urllib.parse.urlencode({"keyword": word, "limit": 10000})
    req = urllib.request.Request(url, headers={"User-Agent": "stockbotTOM research (personal, low rate)"})
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            items = [x.get("Tdnet", x) for x in d.get("items", [])]
            if len(items) >= 10000:
                raise RuntimeError(f"{key} {word}: 1回の上限に届いた")
            return items
        except Exception as e:
            log(f"backtest_events: {key} {word} 取り直し {k + 1}: {e!r}"[:200])
            time.sleep(20 * (k + 1))
    raise RuntimeError(f"{key} {word}: 取れなかった")


def quarters(span: tuple[str, str]) -> list[tuple[str, str]]:
    s = pd.date_range(span[0], span[1], freq="QS")
    return [(a.strftime("%Y%m%d"), (a + pd.offsets.QuarterEnd(0)).strftime("%Y%m%d")) for a in s]


def download_list(path: str, log=print) -> None:
    rows = []
    for a, b in quarters(LIST_SPAN):
        got = {}
        for w in WORDS:
            items = _get(f"{a}-{b}", w, log)
            got[w] = len(items)
            rows += [(x["id"], x["pubdate"], x["company_code"], x["title"]) for x in items]
            time.sleep(3)
        log(f"backtest_events: {a}〜{b} {got}")
    df = pd.DataFrame(rows, columns=["id", "pubdate", "code", "title"]).drop_duplicates("id").sort_values(["pubdate", "id"])
    df.to_csv(path, index=False)
    log(f"backtest_events: 一覧 {len(df)} 件")


# ==========================================
# 題名の分け方
# ==========================================

NOT_NEW = re.compile(r"訂正|経過|中止|取消|撤回|延期|変更|修正(?!\（?増配)")
BB_YES = re.compile(r"自己株式.*(取得|買付|買い付け|買受)|(取得|買付).*自己株式")
BB_NO = re.compile(r"状況|結果|終了|完了|処分|公開買付|公開買い付け|応募|報酬|譲渡制限|無償|単元未満|所在不明|端数|優先株|種類株|種株式|子会社|"
                   r"親会社|売却|売出|募集|発行|割当|質問|提案|解約|失効|付与|満了|訴訟|信託|持株会|振替|立替|返還|関連会社|一部取得の")
UP_YES = re.compile(r"増配|復配")
UP_NO = re.compile(r"減配|無配|提案|子会社|質問|見送り|未定")


def classify(title: str) -> str | None:
    """題名から、自社株買いの決定（buyback）・増配（div_up）・それ以外（None）に分ける。"""
    t = re.sub(r"\s", "", str(title))
    if re.search(r"訂正|経過|中止|取消|撤回|延期", t):
        return None
    if BB_YES.search(t) and not BB_NO.search(t) and not re.search(r"変更|修正", t):
        return "buyback"
    if UP_YES.search(t) and not UP_NO.search(t):
        return "div_up"
    return None


def tostnet(title: str) -> bool:
    return bool(re.search(r"ToSTNeT|ＴｏＳＴＮｅＴ|TOSTNET|立会外|N-NET|J-NET|終値取引", str(title), re.I))


def to_ticker(code: str) -> str | None:
    c = str(code).strip()
    if len(c) == 5 and c.endswith("0"):
        return c[:4] + ".T"
    return c + ".T" if len(c) == 4 else None


def events(df: pd.DataFrame) -> pd.DataFrame:
    """一覧 → 出来事（種類・銘柄・発表の日時）。同じ銘柄・同じ日・同じ種類は、いちばん早い時刻にまとめる。"""
    x = df.assign(kind=df["title"].map(classify), ticker=df["code"].map(to_ticker), tost=df["title"].map(tostnet))
    x = x.dropna(subset=["kind", "ticker"])
    x["ts"] = pd.to_datetime(x["pubdate"])
    x["day"] = x["ts"].dt.normalize()
    g = x.groupby(["kind", "ticker", "day"])
    return g.agg(ts=("ts", "min"), tost=("tost", "max"), n=("ts", "size")).reset_index().sort_values(["ts", "ticker"])


def show_titles(df: pd.DataFrame, log=print) -> None:
    t = df["title"].str.replace(r"\s", "", regex=True).str.replace(r"[0-9０-９]+", "#", regex=True)
    k = df["title"].map(classify)
    for word in WORDS:
        m = df["title"].str.contains(word)
        log(f"\n## 「{word}」 {int(m.sum())} 件")
        for kind in ("buyback", "div_up", None):
            s = m & (k.isna() if kind is None else (k == kind))
            vc = t[s].value_counts()
            log(f"--- {kind or '使わない'}: {int(s.sum())} 件・題名 {len(vc)} 種類")
            for name, n in vc.head(28).items():
                log(f"   {n:5d}  {name[:110]}")
            rare = vc[vc == 1]
            for name in rare.sample(min(22, len(rare)), random_state=1).index:
                log(f"       ・  {name[:110]}")
    e = events(df)
    log("\n年ごとの件数（銘柄×日）")
    log(e.assign(y=e["day"].dt.year).groupby(["kind", "y"]).size().unstack(0).to_string())


def main(argv: list[str]) -> int:
    if argv and argv[0] == "list" and len(argv) == 2:
        download_list(argv[1])
        return 0
    if argv and argv[0] == "titles" and len(argv) == 2:
        show_titles(pd.read_csv(argv[1], dtype=str))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

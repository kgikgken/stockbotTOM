"""ある日の相場を、AI に見せる「場面」の文章にする。過去の日でも今日でも同じ書式。

引けの時点の値で書く（本人は引けの少し前に決めていたので、その代わり）。銘柄名・日付・指数の水準は伏せられる（テスト用）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import Bars, market, sector_table

MIN_TOV = 1e8                      # 候補にする売買代金（円）


def pct(x, d: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) or abs(x) > 5 else f"{x * 100:+.{d}f}%"         # 500% を超える値は、データの誤りとみなす


def yen(x) -> str:
    return "—" if not np.isfinite(x) else (f"{x:,.0f}円")


def oku(x) -> str:
    return "—" if not np.isfinite(x) else (f"{x / 1e8:,.0f}億" if x >= 1e9 else f"{x / 1e8:.1f}億")


def market_text(b: Bars, f: dict, day, m: dict | None = None) -> str:
    d = pd.Timestamp(day)
    m = m or market(b, f, d)
    n = b.index["^N225"]
    k = n.index.get_loc(d)
    row, prev = n.iloc[k], n["Close"].iloc[k - 1]
    o, h, lo = (row[c] / prev - 1 for c in ("Open", "High", "Low"))
    run = n["Close"].pct_change().iloc[k - 4:k].tolist()
    return "\n".join([
        f"- 前の晩の米国: S&P500 {pct(m['sp500_prev'])}、ナスダック {pct(m['nasdaq_prev'])}",
        f"- 日経平均: 今日 {pct(m['n225_ret1'])}（寄り {pct(o)}・高値 {pct(h)}・安値 {pct(lo)}）。その前の4日は {'、'.join(pct(x) for x in run)}",
        f"- 日経平均の位置: 5日で {pct(m['n225_ret5'])}、20日で {pct(m['n225_ret20'])}、25日線から {pct(m['n225_dev25'])}"
        f"（線の向きは5日で {pct(m['n225_slope25'])}）、60日の高値から {pct(m['n225_from_hi60'])}",
        f"- 市場全体: 上がった株 {m['up']:.0%}、1銘柄の平均 {pct(m['ew_ret1'])}。25日線から20%以上下の株 {m['dev_le20']:.1%}、30%以上下の株 {m['dev_le30']:.1%}",
    ])


def sector_text(f: dict, sec: pd.Series, day, top: int = 10, bottom: int = 3) -> str:
    t = sector_table(f, sec, pd.Timestamp(day))
    t = t[t["n"] >= 4]
    line = lambda r: f"- {r.Index}: {pct(r.ret1)}（上がった株 {r.up:.0%}、出来高 {r.vr:.1f}倍、5日で {pct(r.ret5)}、売買代金 {oku(r.tov)}）"
    a = [line(r) for r in t.head(top).itertuples()]
    z = [line(r) for r in t.tail(bottom).itertuples()]
    return "\n".join(a + ["- （中略）"] + z)


def ranking(f: dict, day, n: int = 20, floor: float = MIN_TOV) -> list:
    """本人が見ていた画面にならう: 値上がり率・出来高・売買代金のランキングに入った、上がっている銘柄。"""
    d = pd.Timestamp(day)
    x = pd.DataFrame({k: f[k].loc[d] for k in ("ret1", "shares", "tov")})
    x = x[(x["tov"] >= floor) & (x["ret1"] > 0)]
    out: list = []
    for k in ("ret1", "shares", "tov"):
        out += [t for t in x.sort_values(k, ascending=False).index[:n] if t not in out]
    return out


def sunk(f: dict, day, n: int = 20, floor: float = 5e8) -> list:
    """25日線から大きく下に離れた、売買代金の多い銘柄。"""
    d = pd.Timestamp(day)
    x = pd.DataFrame({k: f[k].loc[d] for k in ("dev25", "tov25")})
    x = x[(x["tov25"] >= floor) & x["dev25"].notna()]
    return x.sort_values("dev25").index[:n].tolist()


def stock_table(f: dict, sec: pd.Series, day, tickers: list, labels: list | None = None) -> str:
    d = pd.Timestamp(day)
    g = lambda k, t: float(f[k].at[d, t])
    head = ["番号", "業種", "株価", "今日", "寄り", "引けの位置", "5日", "20日", "25日線から", "60日高値から", "出来高", "売買代金"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, t in enumerate(tickers):
        pos = g("pos", t)
        rows.append("| " + " | ".join([
            labels[i] if labels else f"{i + 1:02d}", sec[t], yen(g("px", t)), pct(g("ret1", t)), pct(g("gap", t)),
            "—" if not np.isfinite(pos) else f"{pos:.2f}", pct(g("ret5", t), 0), pct(g("ret20", t), 0), pct(g("dev25", t), 0),
            pct(g("hi60", t), 0), f"{g('vr', t):.1f}倍" if np.isfinite(g("vr", t)) else "—", oku(g("tov", t))]) + " |")
    return "\n".join(rows)


def scene(b: Bars, f: dict, sec: pd.Series, day, tickers: list | None = None, labels: list | None = None, holding: str = "なし",
          note: str = "") -> str:
    tickers = ranking(f, day) if tickers is None else tickers
    parts = ["■地合い", market_text(b, f, day), "", "■業種（強い順。1銘柄の平均）", sector_text(f, sec, day), "",
             f"■いま持っている株: {holding}"]
    if note:
        parts += [f"■ほかに分かっていること: {note}"]
    parts += ["", "■候補（引けの位置は 1.00 が高値引け、0.00 が安値引け。出来高は直近25日の平均の何倍か）", stock_table(f, sec, day, tickers, labels)]
    return "\n".join(parts)

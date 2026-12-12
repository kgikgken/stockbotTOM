"""地合い（相場全体）: 本人がよく見ている指標。

- ヒンデンブルグ・オーメン（本人いわく「歩くヒンデンブルグオーメン」）: 相場全体が高いところで、
  新高値の銘柄と新安値の銘柄がどちらも多く、2極化しているときに大きな下げが来やすい
- 騰落レシオ（25日）
- 年初来高値と年初来安値の数（1〜3月は前年の1月から数える）。両方が多いときは危ない
- 225の25日線からの乖離率（上下8%前後で行き過ぎ）と、52週高値からの下落率（−10%は分かれ目）
- 恐怖指数 VIX（極端な相場で道しるべになる）
- 市場全体の売買代金

日経平均と VIX、TOPIX の代わりの ETF（1306）は yfinance で取る。騰落と売買代金はこのボットが
毎日取っている全銘柄（4か月分）から、年初来高値・安値は流動性を満たす銘柄の2年分の日足から数える
（取引所の公式の数字とは少しずれる）。
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .common import _col

HO_SHARE = 0.022        # ヒンデンブルグ: 新高値・新安値がどちらも銘柄数の2.2%以上
NH_MIN_DAYS = 20        # 年初来の判定に最低限ほしい本数
DRAWDOWN_ALERT = -0.10  # 日経平均の52週高値からの下落率: −10%は調整かトレンド転換かの分かれ目（M7）
KEEP_DAYS = 90          # 騰落を数えるために残す日数


class BreadthCollector:
    """main.py の銘柄ループで、取れた日足を1本ずつ渡してもらう。"""

    def __init__(self) -> None:
        self.closes: Dict[str, pd.Series] = {}
        self.turnover: Dict[str, pd.Series] = {}
        self.nh: Dict[str, pd.Timestamp] = {}
        self.nl: Dict[str, pd.Timestamp] = {}
        self.hl_seen: Dict[str, pd.Timestamp] = {}   # 新高値・新安値を判定できた銘柄（分母）
        self.last_date: Dict[str, pd.Timestamp] = {}

    @staticmethod
    def _series(df: pd.DataFrame):
        try:
            c = _col(df, "Close").dropna()
            h = _col(df, "High").reindex(c.index)
            l = _col(df, "Low").reindex(c.index)
            v = _col(df, "Volume").reindex(c.index).fillna(0.0)
        except Exception:
            return None
        idx = pd.DatetimeIndex(c.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        idx = idx.normalize()
        c.index = h.index = l.index = v.index = idx
        return c, h, l, v, idx

    def add(self, ticker: str, df: pd.DataFrame) -> None:
        """騰落・売買代金用（日報の銘柄ループの日足。長ければ新高値・新安値も見る）。"""
        got = self._series(df)
        if got is None or len(got[0]) < 30:
            return
        c, h, l, v, idx = got
        self.closes[ticker] = c.iloc[-KEEP_DAYS:]
        self.turnover[ticker] = (c * v).iloc[-25:]
        self.last_date[ticker] = idx[-1]
        self._highs_lows(ticker, h, l, idx)

    def add_long(self, ticker: str, df: pd.DataFrame) -> None:
        """新高値・新安値用（1年分の日足）。"""
        got = self._series(df)
        if got is None:
            return
        c, h, l, v, idx = got
        self._highs_lows(ticker, h, l, idx)

    def _highs_lows(self, ticker: str, h: pd.Series, l: pd.Series, idx: pd.DatetimeIndex) -> None:
        """年初来高値・安値（M2）。年初来の起点からのデータがない銘柄（上場が新しい等）は数えない。"""
        start = ytd_start(idx[-1])
        if idx[0] > start + pd.Timedelta(days=10):
            return
        mask = idx >= start
        hh = h[mask]
        ll = l[mask]
        if len(hh) < NH_MIN_DAYS:
            return
        self.hl_seen[ticker] = idx[-1]
        self.nh.pop(ticker, None)
        self.nl.pop(ticker, None)
        if hh.iloc[-1] >= hh.iloc[:-1].max():
            self.nh[ticker] = idx[-1]
        if ll.iloc[-1] <= ll.iloc[:-1].min():
            self.nl[ticker] = idx[-1]


def ytd_start(last: pd.Timestamp) -> pd.Timestamp:
    """年初来の起点。日本の数え方で、1〜3月は前年の1月から、4月以降はその年の1月から（M2）。"""
    year = last.year - 1 if last.month <= 3 else last.year
    return pd.Timestamp(year=year, month=1, day=1)


def _ema(x: pd.Series, span: int) -> pd.Series:
    return x.ewm(span=span, adjust=False).mean()


def compute(col: BreadthCollector, fetch: Optional[Callable[[str], Optional[pd.DataFrame]]] = None) -> dict:
    """集めた日足から地合いの数字を出す。fetch(ticker) は指数の日足（1年）を返す関数。"""
    out: dict = {"ok": False}
    if len(col.closes) < 100:
        return out
    # 基準日: 銘柄の4割以上がそろっている最終日（古いデータの銘柄が混じっても最新の日を使う）
    counts = pd.Series(list(col.last_date.values())).value_counts()
    enough = counts[counts >= len(col.last_date) * 0.4]
    ref = enough.index.max() if len(enough) else counts.idxmax()
    closes = pd.DataFrame({t: s for t, s in col.closes.items() if col.last_date[t] == ref})
    closes = closes.sort_index()
    closes = closes[closes.index <= ref].iloc[-KEEP_DAYS:]
    chg = closes.diff().iloc[1:]
    adv = (chg > 0).sum(axis=1)
    dec = (chg < 0).sum(axis=1)
    n_issues = int(closes.iloc[-1].notna().sum())
    out["date"] = ref
    out["issues"] = n_issues
    out["adv"] = int(adv.iloc[-1])
    out["dec"] = int(dec.iloc[-1])
    d25 = dec.iloc[-25:].sum()
    out["ad_ratio25"] = float(adv.iloc[-25:].sum() / d25 * 100.0) if d25 > 0 else float("nan")
    rana = ((adv - dec) / (adv + dec).replace(0, np.nan) * 1000.0).fillna(0.0)
    out["mcclellan"] = float((_ema(rana, 19) - _ema(rana, 39)).iloc[-1])
    nh = sum(1 for t, d in col.nh.items() if d == ref)
    nl = sum(1 for t, d in col.nl.items() if d == ref)
    hl_issues = sum(1 for t, d in col.hl_seen.items() if d == ref)
    out["new_highs"], out["new_lows"], out["hl_issues"] = nh, nl, hl_issues
    tov = pd.DataFrame({t: s for t, s in col.turnover.items() if col.last_date[t] == ref}).sort_index()
    tov = tov[tov.index <= ref]
    daily_tov = tov.sum(axis=1)
    out["turnover"] = float(daily_tov.iloc[-1])
    prev = daily_tov.iloc[-21:-1]
    out["turnover_ratio"] = float(daily_tov.iloc[-1] / prev.mean()) if len(prev) >= 10 and prev.mean() > 0 else float("nan")

    # 指数（日経平均・TOPIX の代わりの ETF・VIX）
    n225 = topix = vix = None
    if fetch is not None:
        n225, topix, vix = fetch("^N225"), fetch("1306.T"), fetch("^VIX")
    out["n225_dev25"] = float("nan")
    out["n225_drawdown"] = float("nan")
    if n225 is not None and len(n225) >= 26:
        c = _col(n225, "Close").dropna()
        out["n225_dev25"] = float(c.iloc[-1] / c.iloc[-25:].mean() - 1.0)
        out["n225_drawdown"] = float(c.iloc[-1] / c.iloc[-245:].max() - 1.0)
    topix_up = None
    if topix is not None and len(topix) >= 51:
        c = _col(topix, "Close").dropna()
        topix_up = bool(c.iloc[-1] > c.iloc[-51])
    out["topix_up50"] = topix_up
    out["vix"] = float(_col(vix, "Close").dropna().iloc[-1]) if vix is not None and len(vix) else float("nan")

    share_ok = hl_issues >= 100 and nh >= hl_issues * HO_SHARE and nl >= hl_issues * HO_SHARE
    out["hindenburg"] = bool(share_ok and nh <= 2 * nl and out["mcclellan"] < 0 and topix_up is not False)
    out["ok"] = True
    return out


def lines(b: dict) -> List[str]:
    """LINE に載せる地合いの行。"""
    if not b or not b.get("ok"):
        return ["地合いの数字は今日は取れず。"]
    out: List[str] = []
    ad = b["ad_ratio25"]
    ad_note = "（過熱）" if ad >= 120 else "（売られすぎ）" if ad <= 70 else ""
    out.append(f"騰落レシオ(25日) {ad:.0f}{ad_note}")
    if b.get("hl_issues", 0) >= 100:
        out.append(f"年初来高値{b['new_highs']}・年初来安値{b['new_lows']}（{b['hl_issues']}銘柄）")
    if b["hindenburg"]:
        out.append("⚠ ヒンデンブルグ・オーメン点灯（高値圏で2極化。大きな下げに注意）")
    elif b.get("hl_issues", 0) >= 100:
        out.append("ヒンデンブルグ・オーメン: 点灯なし")
    else:
        out.append("ヒンデンブルグ・オーメン: 今日は判定できず（年初来の日足が足りない）")
    parts: List[str] = []
    dev = b["n225_dev25"]
    if np.isfinite(dev):
        note = "（上に行き過ぎ）" if dev >= 0.08 else "（下に行き過ぎ）" if dev <= -0.08 else ""
        parts.append(f"225の25日線乖離 {dev * 100:+.1f}%{note}")
    dd = b.get("n225_drawdown", float("nan"))
    if np.isfinite(dd):
        note = "（調整かトレンド転換かの分かれ目）" if dd <= DRAWDOWN_ALERT else ""
        parts.append(f"52週高値から{dd * 100:+.1f}%{note}")
    vix = b["vix"]
    if np.isfinite(vix):
        note = "（恐怖が極端）" if vix >= 30 else ""
        parts.append(f"VIX {vix:.1f}{note}")
    if parts:
        out.append(" ／ ".join(parts))
    tv = b["turnover"]
    ratio = b["turnover_ratio"]
    if np.isfinite(tv) and tv > 0:
        r = f"（20日平均の{ratio:.1f}倍）" if np.isfinite(ratio) else ""
        amount = f"{tv / 1e12:.1f}兆円" if tv >= 1e12 else f"{tv / 1e8:,.0f}億円"
        out.append(f"対象銘柄の売買代金 {amount}{r}")
    return out


def fetch_index(ticker: str, period: str = "1y") -> Optional[pd.DataFrame]:
    """指数の日足を1本取る（失敗したら None）。"""
    try:
        import yfinance as yf

        df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    return df

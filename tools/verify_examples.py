"""新天地さんが自分で挙げた実例で、ボットの判定を確かめる（文書「新天地流の手法と再現チェック」の4章）。

各例の期間の営業日ごとに、その日までのデータだけで判定する（先のデータは見ない）。
週足と月足は日足からつくるので、その週・その月の途中までの足になる。月足は締まった月だけを使う。

使い方: python tools/verify_examples.py [--dump フォルダ]
  yfinance でデータを取るので、ネットにつながる所で動かす。--dump を付けると、取った日足を CSV で残す
  （ネットにつながらない所で、同じデータで調べ直すため）。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import shintenchi as sh  # noqa: E402
from shintenchi.common import ohlcv  # noqa: E402

# (銘柄, 名前, 期間の始め, 終わり, 期待するサイン（キーか表示の一部）, 本人の話, 出典)
EXAMPLES = [
    ("6619.T", "ダブル・スコープ", "2020-12-21", "2021-01-08", ["tl_break"],
     "トレンドラインを超えるとき", "メルマガ題名 2021/1/6"),
    ("6366.T", "千代田化工建設", "2020-12-21", "2021-01-08", ["inv_hs", "double_bottom", "triangle_up", "asc_triangle_up"],
     "ネックラインを抜くとき", "メルマガ題名 2021/1/7"),
    ("6920.T", "レーザーテック", "2021-01-04", "2021-01-15", ["陰の包み足"],
     "最高値圏での陰線の包み足", "メルマガ題名 2021/1/14"),
    ("6920.T", "レーザーテック", "2021-01-04", "2021-01-15", ["はらみ足"],
     "最高値圏で出るはらみ足は売りサイン", "メルマガ題名 2021/1/16"),
    ("6920.T", "レーザーテック", "2021-01-04", "2021-01-15", ["毛抜き天井"],
     "毛抜き天井（日足か週足かは題名からわからない）", "メルマガ題名 2021/1/16"),
    ("8035.T", "東京エレクトロン", "2021-01-06", "2021-01-15", ["宵の明星"],
     "宵の明星になるかもしれない", "メルマガ題名 2021/1/16"),
    ("^N225", "日経平均", "2021-01-25", "2021-01-29", ["週足の陰の包み足"],
     "225は週足で包み足。売りサイン", "メルマガ題名 2021/1/29"),
    ("6619.T", "ダブル・スコープ", "2022-01-03", "2022-09-30",
     ["asc_triangle_w", "asc_support_w", "long_high", "base", "retest"],
     "週足の上昇三角形（大相場の前触れ）", "MONEY VOICE 2022/9/6"),
    ("9101.T", "日本郵船", "2020-10-01", "2021-06-30", ["long_high", "base", "retest"],
     "何年も抜けなかった値段を抜けて大相場", "MONEY VOICE 2022/12/15"),
    ("5301.T", "東海カーボン", "2017-01-04", "2017-12-29", ["long_high", "base", "retest"],
     "何年も抜けなかった値段を抜けて大相場", "MONEY VOICE 2022/12/15"),
    ("4528.T", "小野薬品", "2012-06-01", "2014-12-30", ["long_high", "base", "retest"],
     "バブル期以来の高値の更新", "MONEY VOICE 2022/12/15"),
    ("4113.T", "田岡化学", "2015-01-05", "2019-12-30", ["long_high", "base", "retest"],
     "分割調整後のバブル期高値を抜けて大きく上昇", "MONEY VOICE 2022/12/15"),
    ("2700.T", "木徳神糧", "2025-12-01", "2025-12-12", ["月足の毛抜き天井"],
     "月足の歴史的な毛抜き天井", "X 2025/12/1"),
    ("3103.T", "ユニチカ", "2026-02-18", "2026-03-31", ["half"],
     "上げ幅の半分で切り返した（1回目）", "X 2026/4/21"),
    ("3103.T", "ユニチカ", "2026-04-20", "2026-05-15", ["half"],
     "上げ幅の半分の2500円あたりがサポート（2回目）", "X 2026/4/27"),
    ("1803.T", "清水建設", "2026-04-20", "2026-04-30", ["天井圏", "値動きが荒い", "戻りが高値を抜けない", "レンジ", "三角保ち合い"],
     "売り抜けの真っ最中（大きなレンジの上下動）", "X 2026/4/27"),
]


def _download(ticker: str) -> Optional[pd.DataFrame]:
    import yfinance as yf

    try:
        raw = yf.download(ticker, period="max", interval="1d", auto_adjust=False, progress=False)
    except Exception as e:  # noqa: BLE001
        print(f"{ticker}: 取得に失敗 {e!r}")
        return None
    return ohlcv(raw)


def _resample(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return d.resample(rule).agg(agg).dropna(subset=["Close"])


def judge(daily: pd.DataFrame, day: pd.Timestamp) -> Dict[str, List[str]]:
    """day までのデータだけで、その日の判定を出す。"""
    upto = daily[daily.index <= day]
    d_raw = upto.iloc[-520:]
    w_raw = _resample(upto.iloc[-2700:], "W-FRI").iloc[-520:]
    try:
        m_raw = _resample(upto.iloc[-2700:], "MS")
    except ValueError:
        m_raw = None
    w = sh.analyze_weekly(w_raw, m_raw)
    found: Dict[str, List[str]] = {"stage": [w["stage"]], "weekly": [], "daily": [], "warn": [], "bottom": []}
    for key in ("long_high", "retest", "saucer", "base", "asc_triangle", "asc_support", "trendline"):
        if w.get(key):
            found["weekly"].append({"asc_triangle": "asc_triangle_w", "asc_support": "asc_support_w",
                                    "trendline": "tl_w"}.get(key, key))
    found["warn"].extend(w.get("tops", []))
    found["bottom"].extend(w.get("bottoms", []))
    d = sh.daily_frame(d_raw)
    if d is not None:
        f = sh.daily.formations(d)
        tl = sh.trendlines(d)
        found["daily"].extend(sh.granville(d))
        found["daily"].extend(k for k in tl if k in ("tl", "tl_break"))
        found["daily"].extend(sh.daily.formation_buys(d, f))
        found["daily"].extend(sh.daily.candle_buys(d))
        if sh.half_retrace(d):
            found["daily"].append("half")
        if sh.bb_squeeze_breakout(d):
            found["daily"].append("bb_squeeze")
        if sh.dormant_ignition(d):
            found["daily"].append("dormant")
        found["warn"].extend(sh.danger_signals(d, f, tl))
        found["bottom"].extend(sh.bottom_signals(d))
    return found


def _hit(found: Dict[str, List[str]], expect: List[str]) -> List[str]:
    items = [x for v in found.values() for x in v]
    return [x for x in items if any(e == x or e in x for e in expect)]


def main() -> int:
    dump = sys.argv[sys.argv.index("--dump") + 1] if "--dump" in sys.argv else ""
    if dump:
        os.makedirs(dump, exist_ok=True)
    cache: Dict[str, Optional[pd.DataFrame]] = {}
    lines = ["| 銘柄 | 本人の話（出典） | 期間 | 結果 | 最初に出た日と中身 | その期間の局面 |",
             "| --- | --- | --- | --- | --- | --- |"]
    n_ok = 0
    misses: List[str] = []
    for ticker, name, start, end, expect, note, src in EXAMPLES:
        if ticker not in cache:
            cache[ticker] = _download(ticker)
            if dump and cache[ticker] is not None:
                cache[ticker].to_csv(os.path.join(dump, ticker.replace("^", "_") + ".csv"))
        daily = cache[ticker]
        if daily is None or len(daily) < 300:
            lines.append(f"| {name}（{ticker}） | {note}（{src}） | {start}〜{end} | データなし | | |")
            continue
        days = daily.index[(daily.index >= pd.Timestamp(start)) & (daily.index <= pd.Timestamp(end))]
        first = None
        stages: Dict[str, int] = {}
        for day in days:
            try:
                found = judge(daily, day)
            except Exception as e:  # noqa: BLE001
                print(f"{ticker} {day.date()}: 判定でエラー {e!r}")
                continue
            stages[found["stage"][0]] = stages.get(found["stage"][0], 0) + 1
            hits = _hit(found, expect)
            if hits and first is None:
                first = (day, hits)
        st = " ".join(f"{k}{v}" for k, v in sorted(stages.items(), key=lambda x: -x[1]))
        if first:
            n_ok += 1
            lines.append(f"| {name}（{ticker}） | {note}（{src}） | {start}〜{end} | 出た | "
                         f"{first[0].date()} {'・'.join(dict.fromkeys(first[1]))} | {st} |")
        else:
            lines.append(f"| {name}（{ticker}） | {note}（{src}） | {start}〜{end} | 出ない | | {st} |")
            if "--print-misses" in sys.argv:
                # 出なかった例は、調べ直せるように期間の手前から日足をログに出す（DATA,銘柄,日付,始,高,安,終,出来高）
                pos = daily.index.get_indexer([days[-1]])[0] if len(days) else len(daily) - 1
                for day, r in daily.iloc[max(0, pos - 800):pos + 1].iterrows():
                    misses.append(f"DATA,{ticker},{day.date()},{r.Open:.4f},{r.High:.4f},{r.Low:.4f},{r.Close:.4f},{r.Volume:.0f}")
    print("\n".join(lines))
    print(f"\n本人の実例 {len(EXAMPLES)} 件のうち、期間中にサインが出たもの: {n_ok} 件")
    if misses:
        print("\n".join(dict.fromkeys(misses)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

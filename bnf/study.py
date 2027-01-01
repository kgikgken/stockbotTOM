"""本人の記録と当時の日足の突き合わせ（GitHub Actions の中で動かす。.github/workflows/bnf.yml）。

    python -m bnf.study check  PX.npz OUTDIR   … どの銘柄・どの日の足が取れたか、当時の値段に戻せているか
    python -m bnf.study export PX.npz OUTDIR   … 調べる日の「形」だけを書き出す（株価そのものは書き出さない）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockbot.data import load_universe

from . import records
from .features import compute, load, market, sectors

KEY_DAYS = ("2004-04-12", "2004-04-14", "2005-02-25", "2005-03-01", "2005-03-02")


def check(b, f, out: Path, log=print) -> None:
    log(f"check: {b.dates[0]} 〜 {b.dates[-1]}（{len(b.dates)} 日 × {len(b.tickers)} 銘柄）")
    have = b.C.notna()
    for y in range(2000, 2010):
        rows = have[have.index.year == y]
        vol = (b.V.fillna(0) > 0)[have.index.year == y]
        log(f"check: {y} 年 足のある銘柄 {int(rows.any().sum())}、1日あたり 足 {rows.sum(axis=1).median():.0f}・出来高あり {vol.sum(axis=1).median():.0f}")
    h = records.holds()
    for d, g in h[h["kind"] == "hold"].groupby("date"):
        ok, miss = [], []
        for _, r in g.iterrows():
            t = f"{r['code']}.T"
            if isinstance(r["code"], str) and t in b.C.columns and pd.notna(b.C.at[d, t]) and pd.notna(f["dev25"].at[d, t]):
                ok.append(f"{r['code']}{r['name'][:6]} {f['px'].at[d, t]:.0f}円 {f['ret1'].at[d, t]:+.1%} 25日線{f['dev25'].at[d, t]:+.0%} "
                          f"出来高{f['vr'].at[d, t]:.1f}倍 代金{f['tov'].at[d, t] / 1e8:.1f}億 引け位置{f['pos'].at[d, t]:.2f} 翌朝{f['on'].at[d, t]:+.1%}")
            else:
                miss.append(f"{r['code']}{r['name'][:6]}")
        log(f"check: {d.date()} 持ち越し {len(g)}・足あり {len(ok)}")
        for x in ok:
            log("check:   " + x)
        log("check:   足なし " + " ".join(miss))
    n = b.index["^N225"]
    for d in ("2004-04-13", "2007-02-28", "2007-08-17", "2007-09-19", "2008-01-22", "2008-10-10", "2008-10-14", "2008-10-27", "2008-10-28"):
        if pd.Timestamp(d) in n.index:
            r = n.loc[d]
            log(f"check: 日経平均 {d} 始 {r['Open']:.2f} 高 {r['High']:.2f} 安 {r['Low']:.2f} 終 {r['Close']:.2f}")
        else:
            log(f"check: 日経平均 {d} の足が無い")
    for d, t, want in (("2004-04-06", "8308.T", "179円前後（後場寄り）"), ("2004-04-14", "8002.T", "丸紅"), ("2006-07-27", "8306.T", "156万円")):
        if t in b.C.columns:
            log(f"check: {d} {t} 当時の終値 {f['px'].at[pd.Timestamp(d), t]:.0f}（本人の記録: {want}）")


def main(argv: list[str]) -> int:
    step, px, out = argv[0], argv[1], Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    b = load(px)
    f = compute(b)
    {"check": check}[step](b, f, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

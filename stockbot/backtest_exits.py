"""売り方（出口のルール）だけ変えて、過去の候補を答え合わせし直す。選ぶ銘柄・買い方は同じ。

GitHub Actions の中で動かす（.github/workflows/backtest_exits.yml）:
    python -m stockbot.backtest_exits HIST.npz PICKS.csv.gz SH_PICKS.csv.gz OUT.csv.gz

比べるルール（list ごとに同じ候補で）:
- base … 今のルール（stockbot/record.py と同じ。目標・損切り・20営業日。ShortTerm は3営業日）
- be2・be3・be5 … 買ってから終値が買値を N 日続けて上回ったら、次の日から撤退ラインを買値（同値）に上げる。
  目標と期限はそのまま。同値まで下がったら買値で売る（寄りで買値より下に始まったら寄りで売る）。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .backtest import ST_NOFILL, ST_OPEN, ST_SL, ST_TIME, ST_TP, TOPIX_ETF, load
from .config import CFG

R = CFG["run"]
ST_BE = "同値撤退"
MARKET_ENTRY = ("short", "sh_bottom")
VARIANTS = {"base": 0, "be2": 2, "be3": 3, "be5": 5}


def evaluate_be(o, h, l, c, s: int, entry: float, tp: float, sl: float, market_entry: bool, horizon: int,
                fill_days: int, be_days: int) -> tuple:
    """backtest.evaluate と同じ（be_days=0 なら全く同じ）。be_days>0 なら、終値が買値を be_days 日続けて
    上回った次の日から、撤退ラインを買値に上げる。戻り値: (状態, 買った位置, 買値, 売った位置, 売値)"""
    n = len(o)
    if s >= n:
        return ST_OPEN, -1, np.nan, -1, np.nan
    if market_entry:
        fi, fill = s, float(o[s])
    else:
        if not np.isfinite(entry):
            return ST_OPEN, -1, np.nan, -1, np.nan
        fi = -1
        for i in range(s, min(n, s + fill_days)):
            if l[i] <= entry:
                fi, fill = i, float(min(o[i], entry))
                break
        if fi < 0:
            return (ST_NOFILL if n - s >= fill_days else ST_OPEN), -1, np.nan, -1, np.nan
    last = fi + horizon - 1
    stop, raised, streak = sl, False, 0
    for j in range(fi, min(n, last + 1)):
        first = j == fi
        if np.isfinite(stop) and l[j] <= stop:
            px = (stop if fill > stop else fill) if first else min(o[j], stop)
            return (ST_BE if raised else ST_SL), fi, fill, j, px
        if np.isfinite(tp) and h[j] >= tp:
            return ST_TP, fi, fill, j, (tp if first else max(o[j], tp))
        streak = streak + 1 if c[j] > fill else 0
        if be_days and not raised and streak >= be_days and (not np.isfinite(stop) or stop < fill):
            stop, raised = fill, True
    if n > last:
        return ST_TIME, fi, fill, last, float(c[last])
    return ST_OPEN, fi, fill, n - 1, float(c[n - 1])


def run(hist: str, picks_paths: list[str], out: str, log=print) -> pd.DataFrame:
    h = load(hist)
    dates = h["dates"]
    col = {t: j for j, t in enumerate(h["tickers"])}
    picks = pd.concat([pd.read_csv(p) for p in picks_paths], ignore_index=True)
    picks = picks[picks["ticker"].isin(col)].reset_index(drop=True)
    cache: dict = {}

    def series(t):
        if t not in cache:
            j = col[t]
            ok = np.isfinite(h["C"][:, j]) & np.isfinite(h["O"][:, j])
            cache[t] = (dates[ok], *(h[k][ok, j] for k in ("O", "H", "L", "C")))
        return cache[t]

    tx = series(TOPIX_ETF) if TOPIX_ETF in col else None
    rows, mismatch = [], 0
    for r in picks.itertuples(index=False):
        d, o, hh, ll, cc = series(r.ticker)
        s = int(np.searchsorted(d, np.datetime64(r.date, "D"), side="left"))
        market = r.list in MARKET_ENTRY
        horizon = R["short_days"] if r.list == "short" else R["hold_days"]
        entry = np.nan if market else float(r.entry)
        tp = float(r.tp)
        sl = np.nan if r.list == "short" else float(r.sl)
        if r.list.startswith("sh_"):
            tp, sl = round(tp, 2), round(sl, 2)
        for name, n_days in VARIANTS.items():
            if r.list == "short" and name != "base":
                continue
            st, fi, fill, ei, ex = evaluate_be(o, hh, ll, cc, s, entry, tp, sl, market, horizon, R["fill_days"], n_days)
            done = st in (ST_TP, ST_SL, ST_TIME, ST_BE)
            ret = (ex / fill - 1) * 100 if done else np.nan
            tpx = np.nan
            if done and tx is not None:
                a = int(np.searchsorted(tx[0], d[fi]))
                b = int(np.searchsorted(tx[0], d[ei]))
                if a < len(tx[0]) and b < len(tx[0]):
                    tpx = (tx[4][b] / tx[1][a] - 1) * 100
            if name == "base" and (st != r.status or (done and abs(ret - r.ret) > 1e-6)):
                mismatch += 1
            rows.append({"data_date": r.data_date, "date": r.date, "list": r.list, "ticker": r.ticker,
                         "variant": name, "status": st, "ret": ret,
                         "days": (ei - fi + 1) if done else np.nan, "topix": tpx})
    log(f"backtest_exits: {len(picks)} 件 × ルール {len(VARIANTS)}（今のルールとの食い違い {mismatch} 件）")
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    run(sys.argv[1], sys.argv[2:-1], sys.argv[-1])

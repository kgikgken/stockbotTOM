"""別の選び方（株価だけで決まる4つ）を過去で確かめる。ルールは docs/factor_test_plan.md（結果を見る前に決めたもの）。

GitHub Actions の中で動かす（.github/workflows/backtest_factors.yml）:
    python -m stockbot.backtest_factors HIST.npz OUTDIR

毎月（20営業日ごと）、選び方ごとに上位10銘柄を寄りで買い、20営業日目の引けで売る。
TOPIX（1306.T）と、対象の銘柄を全部同じ額ずつ持った場合と比べる。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import TOPIX_ETF, load
from .screen import MIN_AVG_TURNOVER

TOP_N = 10
HOLD = 20
COST = 0.2              # 1回の入れ替えの往復の手数料（%）
JUMP = 0.5              # 1日でこれを超えて動いた銘柄は外す（データの誤りよけ）
FIRST_BUY = "2018-01-05"
LAST_SELL = "2025-12-30"
PATTERNS = ("high52", "mom", "lowvol", "rev")


def factors(c: np.ndarray, v: np.ndarray) -> pd.DataFrame:
    """1銘柄の、足のある毎日の値（その日を「選ぶ日」とみなす）。"""
    s = pd.Series(c)
    out = pd.DataFrame(index=s.index)
    out["turn20"] = (s * pd.Series(v)).rolling(20, min_periods=1).mean()
    out["high52"] = s / s.rolling(250).max()
    out["mom"] = s.shift(20) / s.shift(250) - 1
    lr = np.log(s).diff()
    out["lowvol"] = lr.rolling(60).std()
    out["rev"] = s / s.shift(20) - 1
    out["jump"] = (s.pct_change().abs() > JUMP).astype(float).rolling(250, min_periods=1).max()
    return out


def run(h: dict, universe: pd.DataFrame, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """戻り値: (回ごとの成績, 選んだ銘柄)"""
    dates = h["dates"]
    col = {t: j for j, t in enumerate(h["tickers"])}
    tickers = [t for t in universe["ticker"] if t in col]
    order = {t: i for i, t in enumerate(tickers)}

    # 買う日: 2018-01-05 以降の最初の営業日から20営業日ごと
    i0 = int(np.searchsorted(dates, np.datetime64(FIRST_BUY)))
    buys = []
    i = i0
    while i + HOLD - 1 < len(dates) and dates[i + HOLD - 1] <= np.datetime64(LAST_SELL):
        buys.append(i)
        i += HOLD
    log(f"backtest_factors: {len(buys)} 回（{dates[buys[0]]}〜{dates[buys[-1] + HOLD - 1]}）")

    # 銘柄ごとに、選ぶ日（買う日の前の営業日）の値と、その回の成績（寄りで買って20営業日目の引け）
    rows = []
    for t in tickers:
        j = col[t]
        ok = np.isfinite(h["C"][:, j]) & np.isfinite(h["O"][:, j])
        d = dates[ok]
        if len(d) < 60:
            continue
        o, c, v = h["O"][ok, j], h["C"][ok, j], h["V"][ok, j]
        f = factors(c, v)
        for bi in buys:
            D, t_sel = dates[bi], dates[bi - 1]
            k = int(np.searchsorted(d, t_sel, side="right")) - 1        # 選ぶ日までの最後の足
            if k < 0 or d[k] != t_sel:
                continue                                               # 選ぶ日に足が無い（売買停止など）
            start4 = (pd.Timestamp(D) - pd.DateOffset(months=4)).to_datetime64().astype("datetime64[D]")
            if k - int(np.searchsorted(d, start4)) + 1 < 60:
                continue
            if not (f.at[k, "turn20"] >= MIN_AVG_TURNOVER) or f.at[k, "jump"] > 0:
                continue
            s0 = k + 1                                                 # 買う日（D 以降の最初の足）
            if s0 + HOLD - 1 >= len(d) or d[s0] != D:
                continue
            ret = (c[s0 + HOLD - 1] / o[s0] - 1) * 100
            rows.append({"buy": str(D), "ticker": t, "order": order[t], "ret": ret,
                         "turn20": f.at[k, "turn20"], **{p: f.at[k, p] for p in PATTERNS}})
    df = pd.DataFrame(rows)
    log(f"backtest_factors: 対象の行 {len(df)}（1回あたり平均 {len(df) / max(1, len(buys)):.0f} 銘柄）")

    tx = col.get(TOPIX_ETF)
    months, chosen = [], []
    for bi in buys:
        D = str(dates[bi])
        g = df[df["buy"] == D]
        topix = np.nan
        if tx is not None:
            topix = (h["C"][bi + HOLD - 1, tx] / h["O"][bi, tx] - 1) * 100
        rec = {"buy": D, "sell": str(dates[bi + HOLD - 1]), "n_pool": len(g), "pool": g["ret"].mean(), "topix": topix}
        for p in PATTERNS:
            x = g.dropna(subset=[p])
            if p == "high52":
                x = x.sort_values([p, "turn20", "order"], ascending=[False, False, True])
            elif p == "mom":
                x = x.sort_values([p, "order"], ascending=[False, True])
            else:   # lowvol・rev は小さい順
                x = x.sort_values([p, "order"], ascending=[True, True])
            top = x.head(TOP_N)
            rec[p] = top["ret"].mean() - COST if len(top) == TOP_N else np.nan
            for rank, r in enumerate(top.itertuples(), 1):
                chosen.append({"buy": D, "pattern": p, "rank": rank, "ticker": r.ticker, "value": getattr(r, p),
                               "ret": r.ret})
        months.append(rec)
    return pd.DataFrame(months), pd.DataFrame(chosen)


def summarize(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in PATTERNS + ("pool",):
        x = m[[p, "topix", "buy"]].dropna()
        diff = x[p] - x["topix"]
        yearly = diff.groupby(x["buy"].str[:4]).sum()
        rows.append({
            "pattern": p, "months": len(x), "mean": x[p].mean(), "topix": x["topix"].mean(),
            "excess": diff.mean(), "t": diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))),
            "beat_months": (diff > 0).mean() * 100, "beat_years": int((yearly > 0).sum()), "years": len(yearly),
            "total": (np.prod(1 + x[p] / 100) - 1) * 100, "topix_total": (np.prod(1 + x["topix"] / 100) - 1) * 100,
        })
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    from .data import load_universe

    h = load(argv[0])
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    months, chosen = run(h, load_universe())
    months.to_csv(out / "factor_months.csv", index=False)
    chosen.to_csv(out / "factor_picks.csv.gz", index=False)
    s = summarize(months)
    s.to_csv(out / "factor_summary.csv", index=False)
    print(s.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

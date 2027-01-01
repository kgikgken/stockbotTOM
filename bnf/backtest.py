"""「本人の形」を機械にして、ほかの年にも当てはめる（ルールは docs/bnf_plan_2027-01-01.md の追記2。結果を見る前に決めた）。

GitHub Actions の中で動かす（.github/workflows/bnf.yml）:
    python -m bnf.backtest BNF.npz LATE.npz LONG.npz OUTDIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockbot.backtest_big import index_series
from stockbot.backtest_ideas2 import nw_t
from stockbot.data import load_universe

from . import rule
from .features import Bars, compute, load, sectors

TOP, TOV25, COST = 30, 3e8, 0.001
COSTS = (0.0, 0.001, 0.002)
JUDGE, SPLIT = ("2009-07-01", "2025-12-30"), "2018-01-01"
REF = ("2000-10-01", "2009-06-29")
CLIP = 0.30
NEED = ("ret1", "pos", "vr", "dev25", "hi60", "hi20", "tov", "px")


def cut(b: Bars, start: str, end: str) -> Bars:
    """期間を切り出す（計算に使うメモリを減らすため。指標の助走の分は start に含めておく）。"""
    w = (b.C.index >= start) & (b.C.index <= end)
    return Bars(b.dates[w], b.tickers, *[getattr(b, k)[w] for k in "OHLCV"], b.factor[w], b.index)


def picks(b: Bars, f: dict, sec: pd.Series, span: tuple[str, str]) -> pd.DataFrame:
    """毎日の引けに選ばれる銘柄（地合いでは絞らない）。1行 = 1銘柄。"""
    O = b.O.where(b.O > 0)
    nxt = O.bfill(limit=5).shift(-1)                                       # 次に付いた寄り
    on, nc = nxt / b.C - 1, b.C.bfill(limit=5).shift(-1) / b.C - 1
    prev = (b.C.ffill(limit=5).shift(1) * b.factor)
    idx, rows = b.C.index, []
    for i in np.flatnonzero((idx >= span[0]) & (idx <= span[1])):
        if i + 1 >= len(idx):
            break
        d = idx[i]
        u = pd.DataFrame({k: f[k].iloc[i] for k in NEED})
        u["tov25"], u["sec"] = f["tov25"].iloc[i], sec
        u["on"], u["nc"] = on.iloc[i].clip(-CLIP, CLIP), nc.iloc[i].clip(-CLIP, CLIP)
        u["stop"] = rule.limit_up(b.C.iloc[i] * b.factor.iloc[i], b.H.iloc[i] * b.factor.iloc[i], prev.iloc[i])
        u = u[(u["tov"] >= rule.LIQUID) & u["ret1"].notna()]
        u["sret"] = rule.sector_mean(u)
        u["k"], u["score"] = rule.conditions(u).sum(axis=1), rule.score(u)
        base = u[["on", "nc"]].mean()
        ok = u[(u["k"] >= 5) & (u["tov25"] >= TOV25) & u["score"].notna() & u["on"].notna()]
        g = ok[~ok["stop"]].sort_values("score", ascending=False).head(TOP)
        for r, (t, x) in enumerate(g.iterrows(), 1):
            rows.append((d, idx[i + 1], t, r, int(x["k"]), x["on"], x["nc"], x["ret1"], x["dev25"], x["vr"]))
        rows.append((d, idx[i + 1], "ALL", 0, len(u), base["on"], base["nc"], u["ret1"].mean(), np.nan, float(ok["stop"].sum())))
    return pd.DataFrame(rows, columns=["date", "next", "ticker", "rank", "k", "on", "nc", "ret1", "dev25", "vr"])


def nightly(p: pd.DataFrame, col: str = "on", top: int = TOP, k: int = 5) -> pd.DataFrame:
    """1晩ごとの成績（資金全体に対する割合、費用の前）と、持った割合。"""
    a = p[p["ticker"] == "ALL"].set_index("date")
    g = p[(p["ticker"] != "ALL") & (p["k"] >= k) & (p["rank"] <= top)].groupby("date")
    out = pd.DataFrame({"gross": g[col].sum() / top, "held": g.size() / top}).reindex(a.index).fillna(0.0)
    out["all"], out["next"] = a[col], a["next"]
    out.attrs["top"] = top
    return out


def yearly(r: pd.Series) -> float:
    r = r.dropna()
    return float((1 + r).prod() ** (245 / len(r)) - 1) if len(r) else np.nan


def topix_returns(path: str, log=print) -> pd.Series:
    """1306.T を持ち続けたときの1日ごとの成績（分配金込み）。"""
    td, _, tc, tdiv = index_series(path, log)
    c = pd.Series(tc, index=pd.DatetimeIndex(td))
    dd, da = next(iter(tdiv.values()))
    add = pd.Series(0.0, index=c.index)
    for x, v in zip(pd.DatetimeIndex(np.array(dd)), np.array(da, dtype=float)):
        i = c.index.searchsorted(x)
        if 0 < i < len(c):
            add.iloc[i] += v
    return ((c + add) / c.shift(1) - 1).dropna()


def summarize(n: pd.DataFrame, on: pd.Series, top: pd.Series | None, span, name: str, cost: float = COST) -> dict:
    x = n[(n.index >= span[0]) & (n.index <= span[1])]
    use = on.reindex(x.index).fillna(False).astype(bool)
    r = (x["gross"] - cost * x["held"]).where(use, 0.0)
    bought = use & (x["held"] > 0)
    per = (x["gross"] / x["held"] - cost)[bought]
    out = {"name": name, "from": span[0], "to": span[1], "cost": cost, "days": len(x), "nights": int(bought.sum()),
           "names": round(float((x["held"][bought] * n.attrs.get("top", TOP)).mean()), 1), "per_night": float(per.mean()), "win": float((per > 0).mean()),
           "t": float(nw_t(r[bought].to_numpy(), 5)), "year": yearly(r), "worst": float(r.min()),
           "dd": float(((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min()), "all_night": float(x["all"][bought].mean())}
    if top is not None:
        t = top[(top.index >= span[0]) & (top.index <= span[1])]
        out["topix_year"] = yearly(t)
        out["diff"] = out["year"] - out["topix_year"]
    return out


def crash(b: Bars, f: dict, dev: pd.Series, close: pd.Series, span, n: int = 50) -> pd.DataFrame:
    """指数の乖離が直近250日でいちばん深くなった日の引けに大型株を買い、次の日の引けで売る。"""
    low = dev.shift(1).rolling(250, min_periods=200).min()
    day = close.pct_change()
    hit = (dev < low) & (dev <= -0.10) & (day <= -0.02)
    nc, nn = b.C.bfill(limit=5).shift(-1) / b.C - 1, b.O.where(b.O > 0).bfill(limit=5).shift(-1) / b.C - 1
    rows = []
    for d in hit[hit].index:
        if d < pd.Timestamp(span[0]) or d > pd.Timestamp(span[1]) or d not in b.C.index or d == b.C.index[-1]:
            continue
        t = f["tov25"].loc[d].where(nc.loc[d].notna()).sort_values(ascending=False).index[:n]
        rows.append({"date": d.date(), "index_day": day[d], "dev25": dev[d], "before": low[d], "next_open": nn.loc[d, t].mean(),
                     "next_close": nc.loc[d, t].mean(), "index_next": close.shift(-1)[d] / close[d] - 1})
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    early, late, long, out = argv[0], argv[1], argv[2], Path(argv[3])
    out.mkdir(parents=True, exist_ok=True)
    uni = load_universe()
    top = topix_returns(long)
    td, _, tc, _ = index_series(long, log=lambda m: None)
    etf = pd.Series(tc, index=pd.DatetimeIndex(td))
    b0, b1 = load(early, print), load(late, print)
    nk = b0.index["^N225"]["Close"]
    dev = pd.concat([(nk / nk.rolling(25).mean() - 1)[:REF[1]], (etf / etf.rolling(25).mean() - 1)["2009-06-30":]])
    P, C = [], []
    for b, span, s in ((b0, REF, nk), (cut(b1, "2008-06-01", "2018-01-20"), (JUDGE[0], "2017-12-29"), etf),
                       (cut(b1, "2016-10-01", "2026-01-31"), ("2018-01-01", JUDGE[1]), etf)):
        f = compute(b)
        p = picks(b, f, sectors(uni, b.tickers), span)
        print(f"bnf: {span[0]}〜{span[1]} {b.C.shape[1]} 銘柄、選んだ延べ {int((p['ticker'] != 'ALL').sum())}、ストップ高で外した延べ "
              f"{int(p.loc[p['ticker'] == 'ALL', 'vr'].sum())}")
        P.append(p)
        C.append(crash(b, f, s / s.rolling(25).mean() - 1, s, span))
        del f
    p = pd.concat(P, ignore_index=True)
    up = (dev > 0)
    n = nightly(p)
    rows = []
    half1, half2 = (JUDGE[0], "2017-12-29"), (SPLIT, JUDGE[1])
    for span, label in ((JUDGE, "判定の期間"), (half1, "前半"), (half2, "後半"), (REF, "参考 2000-2009"), (("2004-01-05", "2005-12-30"), "参考 2004-2005")):
        for cost in COSTS:
            rows.append(summarize(n, up, top if span[0] >= "2009" else None, span, f"{label}", cost))
    always = pd.Series(True, index=n.index)
    for nm, x, on in (("地合いで休まない", n, always), ("上位10銘柄", nightly(p, top=10), up), ("6つ全部", nightly(p, k=6), up),
                      ("翌日の引けで売る", nightly(p, col="nc"), up)):
        for span in (JUDGE, half1, half2):
            rows.append(summarize(x, on, top, span, f"参考: {nm}"))
    s = pd.DataFrame(rows)
    s.to_csv(out / "bnf_rule_summary.csv", index=False)
    y = []
    r = (n["gross"] - COST * n["held"]).where(up.reindex(n.index).fillna(False), 0.0)
    for k in range(2001, 2026):
        a, t = r[r.index.year == k], top[top.index.year == k]
        y.append({"year": k, "rule": float((1 + a).prod() - 1), "topix": float((1 + t).prod() - 1) if k >= 2010 else np.nan,
                  "nights": int((a != 0).sum())})
    pd.DataFrame(y).to_csv(out / "bnf_rule_years.csv", index=False)
    nn = n.assign(use=up.reindex(n.index).fillna(False).astype(int)).round(6)
    nn.to_csv(out / "bnf_rule_nights.csv.gz")
    cr = pd.concat(C, ignore_index=True)
    cr.to_csv(out / "bnf_crash_days.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(s.round(4).to_string(index=False))
    print(pd.DataFrame(y).round(3).to_string(index=False))
    print(cr.round(4).to_string(index=False))
    j = s[(s["cost"] == COST)].set_index("name")
    main_, a, z = j.loc["判定の期間"], j.loc["前半"], j.loc["後半"]
    ok = (main_["diff"] >= 0.02, a["diff"] > 0 and z["diff"] > 0, main_["t"] >= 2.0)
    print(f"bnf: 合否 年+2%以上 {ok[0]}・前半後半とも上 {ok[1]}・t値2以上 {ok[2]} → {'合格' if all(ok) else '不合格'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

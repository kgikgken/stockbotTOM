"""「上げ」の晩だけ持つ形を、TOPIX の ETF（1306.T の寄りと引け）と比べる。あとから見つけた手がかりの大きさを測るためのもので、合否は決めない。

GitHub Actions の中で動かす（STEP は rule-up）:
    python -m bnf.up BNF.npz LATE.npz LONG.npz OUTDIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockbot.backtest_big import index_series
from stockbot.data import load_universe

from .backtest import JUDGE, REF, cut, nightly, picks, yearly
from .features import compute, load, sectors

NUMBERS = (5, 10, 20, 30)                         # 1晩に買う銘柄の数
COSTS = (0.0, 0.0005, 0.001)
NEAR, DEEP, FLAT = -0.03, -0.05, -0.04
TICKS = ((3000, 1), (5000, 5), (30000, 10), (50000, 50), (300000, 100), (500000, 500), (3000000, 1000))      # いまの呼び値（TOPIX500 以外の株）


def regime(x: pd.DataFrame) -> pd.Series:
    """指示文 手順2 の地合い。x は日経平均の日足（Open・High・Low・Close）。その日の引けまでで決まる。"""
    c = x["Close"]
    ma = c.rolling(25).mean()
    dev, hi60, slope = c / ma - 1, c / x["High"].rolling(60).max() - 1, ma / ma.shift(5) - 1
    low = dev.shift(1).rolling(250, min_periods=200).min()
    r = np.select([(dev < low) & (dev <= DEEP), (dev > 0) & (hi60 > NEAR) & (slope > 0), dev > FLAT], ["急落", "上げ", "ふつう"], "下げ")
    return pd.Series(r, index=x.index).where(hi60.notna() & slope.notna(), "")


def tick(p: pd.Series) -> pd.Series:
    return pd.Series(np.select([p <= a for a, _ in TICKS], [float(b) for _, b in TICKS], 5000.0), index=p.index)


def etf(path: str, log=print) -> pd.DataFrame:
    """1306.T の、引け→翌朝の寄り（on）と、引け→翌日の引け（day）。分配金は落ち日の寄りに足す。"""
    td, to, tc, tdiv = index_series(path, log)
    ix = pd.DatetimeIndex(td)
    o, c, div = pd.Series(to, index=ix, dtype=float), pd.Series(tc, index=ix, dtype=float), pd.Series(0.0, index=ix)
    dd, da = next(iter(tdiv.values()))
    for x, v in zip(pd.DatetimeIndex(np.array(dd)), np.array(da, dtype=float)):
        i = ix.searchsorted(x)
        if 0 < i < len(ix):
            div.iloc[i] += v
    return pd.DataFrame({"on": (o + div).shift(-1) / c - 1, "day": (c + div).shift(-1) / c - 1})


def t_value(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else np.nan


def drawdown(r: pd.Series) -> float:
    c = (1 + r).cumprod()
    return float((c / c.cummax() - 1).min())


def compare(n: dict, reg: pd.Series, e: pd.DataFrame, span, label: str) -> pd.DataFrame:
    """上げの晩だけ（ほかの晩は現金／ほかの時間は TOPIX）。1行 = 銘柄の数×費用。"""
    rows = []
    for k, x in n.items():
        z = x.join(e, how="inner")[span[0]:span[1]].dropna(subset=["on", "day"])
        up = (reg.reindex(z.index) == "上げ") & (z["held"] > 0)
        later = (1 + z["day"]) / (1 + z["on"]) - 1                                        # 翌朝の寄り→翌日の引け（TOPIX）
        for cost in COSTS:
            got = z["gross"] - cost * z["held"]
            cash, swap = got.where(up, 0.0), (1 + got.where(up, z["on"])) * (1 + later) - 1
            gain = (got - z["on"])[up]
            by = gain.groupby(gain.index.year).sum()
            rows.append({"期間": label, "銘柄の数": k, "費用": cost, "晩": int(up.sum()), "1晩": (z["gross"] / z["held"])[up].mean(), "市場の平均": z["all"][up].mean(),
                         "市場との差t": t_value((z["gross"] / z["held"] - z["all"])[up]), "TOPIXの晩": z["on"][up].mean(), "ほかは現金 年": yearly(cash), "その下げ": drawdown(cash),
                         "入れ替え 年": yearly(swap), "入れ替えの下げ": drawdown(swap), "TOPIX 年": yearly(z["day"]), "TOPIXの下げ": drawdown(z["day"]),
                         "上乗せt": t_value(gain), "上乗せの年": f"{int((by > 0).sum())}/{len(by)}"})
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    early, late, long, out = argv[0], argv[1], argv[2], Path(argv[3])
    out.mkdir(parents=True, exist_ok=True)
    uni = load_universe()
    e = etf(long)
    print(f"up: 1306.T {e.index[0].date()}〜{e.index[-1].date()}、寄りが±5%を超える晩 {int((e['on'].abs() > .05).sum())}、寄りが空の晩 {int(e['on'].isna().sum())}")
    b0, b1 = load(early, print), load(late, print)
    reg = pd.concat([regime(b0.index["^N225"].dropna(subset=["Close"]))[:REF[1]], regime(b1.index["^N225"].dropna(subset=["Close"]))["2009-06-30":]])
    P, px = [], []
    for b, span in ((b0, REF), (cut(b1, "2008-06-01", "2018-01-20"), (JUDGE[0], "2017-12-29")), (cut(b1, "2016-10-01", "2026-01-31"), ("2018-01-01", JUDGE[1]))):
        f = compute(b)
        p = picks(b, f, sectors(uni, b.tickers), span)
        P.append(p)
        q = p[(p["ticker"] != "ALL") & (reg.reindex(p["date"]).to_numpy() == "上げ") & (p["rank"] <= 10)]
        raw = pd.Series([f["px"].at[d, t] for d, t in zip(q["date"], q["ticker"])], dtype=float)
        px.append(raw)
        del f
    p = pd.concat(P, ignore_index=True)
    n = {k: nightly(p, top=k) for k in NUMBERS}
    one = pd.concat(px[2:], ignore_index=True)
    print(f"up: 2018〜2025年の「上げ」の晩の上位10銘柄: 株価の真ん中 {one.median():,.0f} 円（25%〜75% {one.quantile(.25):,.0f}〜{one.quantile(.75):,.0f}）、100株の代金の平均 "
          f"{one.mean() * 100:,.0f} 円、買いと売りが1刻みずつ悪いときの費用 真ん中 {(2 * tick(one) / one).median():.3%}・平均 {(2 * tick(one) / one).mean():.3%}")
    pd.set_option("display.width", 260, "display.max_columns", 40)
    s = pd.concat([compare(n, reg, e, JUDGE, "2009-07〜2025"), compare(n, reg, e, (JUDGE[0], "2017-12-29"), "2009-07〜2017"),
                   compare(n, reg, e, ("2018-01-01", JUDGE[1]), "2018〜2025")], ignore_index=True)
    print(s.round(5).to_string(index=False))
    for k, x in n.items():
        z = x[REF[0]:REF[1]]
        up = (reg.reindex(z.index) == "上げ") & (z["held"] > 0)
        d = (z["gross"] / z["held"] - z["all"])[up]
        print(f"up: 参考 2000-10〜2009-06 上位{k}: {len(d)}晩、1晩 {(z['gross'] / z['held'])[up].mean():+.3%}、市場の平均 {z['all'][up].mean():+.3%}、差 {d.mean():+.3%}（t {t_value(d):.1f}）")
    s.to_csv(out / "bnf_up_summary.csv", index=False)
    w = pd.concat([n[30][["all"]]] + [x[["gross", "held"]].add_suffix(f"_{k}") for k, x in n.items()], axis=1).join(e.add_prefix("topix_"))
    w.insert(0, "regime", reg.reindex(w.index))
    w.round(6).to_csv(out / "bnf_up_nights.csv.gz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

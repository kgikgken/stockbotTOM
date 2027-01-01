"""2つの案の確かめの検算（docs/verify_plan_2027-01-01.md の追記）。

    python -m stockbot.backtest_check OLD.npz NEW.npz LONG.npz OUTDIR

案1は20営業日ごとに入れ替えるので、始める日が何日かずれるだけで、選ぶ銘柄も成績も変わる。ここでは、始める日を20通り全部
試して平均する（毎日 1/20 ずつ入れ替えるのと同じ）。backtest_ideas とは別に、表の計算だけで書き直して、計算の間違いも確かめる。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import TOPIX_ETF
from .backtest_big import NEW, OLD, PER_YEAR, index_series, load_prices, on_calendar
from .backtest_events import panel
from .backtest_factors import COST, HOLD
from .backtest_ideas import paid
from .backtest_ideas2 import nw_t

SETS = ("mix", "mix5", "mix3", "B_div", "B_high52", "B_mom", "B_all", "L_all")


def every_day(h: dict, e: dict, topix: tuple, span: tuple[str, str]) -> pd.DataFrame:
    """買う日 b（span の中の毎営業日）ごとの、20営業日の成績（手数料後・配当込み、%）。"""
    td, to, tc, tdiv = topix
    p = panel(h, e, h["dates"])
    dates, C, CF, O, V, cum = p["dates"], p["C"], p["CF"], p["O"], p["V"], p["cum"]
    c = pd.DataFrame(CF)
    high52 = (c / c.rolling(250).max()).to_numpy()
    mom = (c.shift(20) / c.shift(250) - 1).to_numpy()
    i0 = max(1, int(np.searchsorted(dates, np.datetime64(span[0]))))
    i1 = int(np.searchsorted(dates, np.datetime64(span[1]), side="right")) - HOLD
    out = []
    for b in range(i0, i1 + 1):
        q, s = b - 1, b + HOLD - 1
        ok = p["liquid"][q] & np.isfinite(O[b]) & (np.nan_to_num(V[b]) > 0)
        j = np.flatnonzero(ok)
        if len(j) < 100:
            continue
        ret = ((CF[s, j] + cum[s + 1, j] - cum[b + 1, j]) / O[b, j] - 1) * 100
        big = np.argsort(-p["turn20"][q, j], kind="stable")[:100]
        rec = {"b": b, "buy": str(dates[b]), "L_all": ret.mean() - COST, "B_all": ret[big].mean() - COST}
        for name, v in (("B_div", p["divy"]), ("B_high52", high52), ("B_mom", mom)):
            x = v[q, j][big]
            o = big[np.argsort(-np.where(np.isfinite(x), x, -np.inf), kind="stable")]
            n_ok = int(np.isfinite(x).sum())
            for n, tag in ((10, ""), (5, "5"), (3, "3")):
                rec[name + tag] = ret[o[:n]].mean() - COST if n_ok >= n else np.nan
        for tag in ("", "5", "3"):
            rec["mix" + tag] = (rec["B_div" + tag] + rec["B_high52" + tag]) / 2
        a, k = int(np.searchsorted(td, dates[b])), int(np.searchsorted(td, dates[s]))
        rec["topix"] = ((tc[k] + paid(tdiv, TOPIX_ETF, td[a], td[k])) / to[a] - 1) * 100
        out.append(rec)
    return pd.DataFrame(out)


def table(x: pd.DataFrame, period: str) -> list[dict]:
    rows = []
    for col in SETS:
        d = (x[col] - x["topix"]).to_numpy()
        by = [np.nanmean(d[k::HOLD]) * PER_YEAR for k in range(HOLD)]
        yr = pd.Series(d).groupby(x["buy"].str[:4].to_numpy()).mean() * PER_YEAR
        rows.append({"period": period, "what": col, "days": len(d), "per_year": np.nanmean(d) * PER_YEAR, "t": nw_t(d, 25),
                     "worst_start": min(by), "best_start": max(by), "starts_above_0": int(sum(z > 0 for z in by)),
                     "win_years": int((yr > 0).sum()), "years": len(yr), "by_year": yr.round(1).to_dict()})
    return rows


def big_payments(h: dict, e: dict, floor: float = 0.07) -> None:
    """売買代金の大きい銘柄で、1回の配当が株価の7%を超えるもの（単位の誤りが無いか目で見る）。"""
    col = {t: j for j, t in enumerate(h["tickers"])}
    close = pd.DataFrame(h["C"]).ffill().to_numpy()
    turn = pd.DataFrame(h["C"] * h["V"]).rolling(20, min_periods=1).mean().to_numpy()
    for d, t, a in sorted(zip(e["div_dates"], e["div_tickers"], e["div_amounts"])):
        i, j = int(np.searchsorted(h["dates"], d, side="right")) - 1, col.get(t)
        if j is not None and i >= 1 and a > floor * close[i - 1, j] and turn[i - 1, j] >= 3e9:
            print(f"   配当 {t} {d} {a:10.2f} ÷ {close[i - 1, j]:10.1f} = {a / close[i - 1, j] * 100:.1f}%")


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__)
        return 2
    topix = index_series(argv[2])
    out = Path(argv[3])
    out.mkdir(parents=True, exist_ok=True)
    td, _, tc, tdiv = topix
    dd, da = tdiv[TOPIX_ETF]
    for x, y in sorted(zip(dd, da)):           # 比べる相手の分配金が、ふつうの利回り（1〜3%）で入っているか
        i = int(np.searchsorted(td, x))
        if 0 < i < len(td):
            print(f"1306.T 分配金 {x} {y:8.2f}円 ÷ {tc[i - 1]:8.1f}円 = {y / tc[i - 1] * 100:.2f}%")
    xs = {}
    for name, path, span in (("2009-2017", argv[0], OLD), ("2018-2025", argv[1], NEW)):
        h, e = load_prices(path)
        big_payments(h, e)
        xs[name] = every_day(on_calendar(h, topix[0]), e, topix, span)
    xs["2009-2025"] = pd.concat([xs["2009-2017"], xs["2018-2025"]], ignore_index=True)
    rows = [r for name, x in xs.items() for r in table(x, name)]
    s = pd.DataFrame(rows)
    s.to_csv(out / "verify_check_summary.csv", index=False)
    xs["2009-2025"].round(4).to_csv(out / "verify_check_days.csv.gz", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("始める日を20通り全部試した平均（年の差、手数料後・配当込み）")
    print(s.drop(columns="by_year").round(2).to_string(index=False))
    for r in rows:
        if r["what"] in ("mix", "B_div") and r["period"] == "2009-2025":
            print(r["what"], r["by_year"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

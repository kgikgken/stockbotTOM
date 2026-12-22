"""右肩上がりの足切りとフィボナッチ23.6%の枠の当てはめのまとめ。

数え方と合格の目安は docs/trend_fib_plan_2026-12-22.md（結果を見る前に決めたもの。あとから変えない）。

    python -m stockbot.backtest_summary TQ_PICKS TQ_DAYS FIB_PICKS FIB_ALL OUTDIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import ST_NOFILL, ST_SL, ST_TIME, ST_TP
from .backtest_ideas2 import nw_t, welch

DONE = (ST_TP, ST_SL, ST_TIME)
T_MIN, YEARS_MIN, NW_LAG = 2.0, 5, 1
TQ_NAMES = {"off": "足切りなし", "loose": "緩め", "standard": "標準", "strict": "厳しめ"}


def done_rows(df: pd.DataFrame) -> pd.DataFrame:
    """買えて終わった候補（同じ日数の TOPIX があるもの）に、差（diff）と日報の月（month）を付ける。"""
    d = df[df["status"].isin(DONE)].dropna(subset=["ret", "topix"]).copy()
    d["diff"] = d["ret"] - d["topix"]
    d["month"] = d["date"].astype(str).str[:7]
    return d


def verdict(monthly: pd.Series) -> dict:
    """月ごとの値（index は YYYY-MM）から、平均・t 値・プラスの年・合否。"""
    if len(monthly) < 3:
        return {"months": len(monthly), "mean": np.nan, "t": np.nan, "plus_years": 0, "years": 0, "pass": False}
    t = nw_t(monthly.to_numpy(), NW_LAG)
    yr = monthly.groupby(monthly.index.str[:4]).sum()
    plus = int((yr > 0).sum())
    return {"months": len(monthly), "mean": float(monthly.mean()), "t": t, "plus_years": plus, "years": len(yr),
            "pass": bool(monthly.mean() > 0 and t >= T_MIN and plus >= YEARS_MIN)}


def stats(df: pd.DataFrame, name: str, n_days: int, judged: bool) -> dict:
    """一覧1つ分の成績（日報のルール）と、参考の「単純に20営業日」。"""
    d = done_rows(df)
    v = verdict(d.groupby("month")["diff"].mean().sort_index())
    win = d["ret"] > 0
    s = df.dropna(subset=["simple", "topix_simple"])
    s = s.assign(diff=s["simple"] - s["topix_simple"], month=s["date"].astype(str).str[:7])
    sv = verdict(s.groupby("month")["diff"].mean().sort_index())
    share = (lambda st: (d["status"] == st).mean() * 100 if len(d) else np.nan)
    return {
        "name": name, "judged": judged, "picks": len(df), "days": df["date"].nunique(),
        "day_share": df["date"].nunique() / n_days * 100 if n_days else np.nan,
        "nofill": (df["status"] == ST_NOFILL).mean() * 100 if len(df) else np.nan, "trades": len(d),
        "ret": d["ret"].mean(), "topix": d["topix"].mean(), "diff_per_trade": d["diff"].mean(),
        "months": v["months"], "diff_monthly": v["mean"], "t": v["t"], "plus_years": v["plus_years"], "years": v["years"],
        "pass": v["pass"] if judged else np.nan,
        "win": win.mean() * 100 if len(d) else np.nan, "avg_win": d.loc[win, "ret"].mean(),
        "avg_loss": d.loc[~win, "ret"].mean(), "tp": share(ST_TP), "sl": share(ST_SL), "time": share(ST_TIME),
        "simple": s["simple"].mean(), "simple_topix": s["topix_simple"].mean(), "simple_diff_monthly": sv["mean"],
        "simple_t": sv["t"],
    }


def effect(on: pd.DataFrame, off: pd.DataFrame) -> dict:
    """1b: 月ごとの（足切りありの差の平均 − 足切りなしの差の平均）。両方の候補がある月だけ。"""
    a = done_rows(on).groupby("month")["diff"].mean()
    b = done_rows(off).groupby("month")["diff"].mean()
    return verdict((a - b).dropna().sort_index())


def by_year(df: pd.DataFrame) -> dict:
    m = done_rows(df).groupby("month")["diff"].mean()
    return m.groupby(m.index.str[:4]).sum().round(2).to_dict()


def summarize(tq_picks: pd.DataFrame, n_days: int, fib_picks: pd.DataFrame,
              fib_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    v = {k: tq_picks[tq_picks["variant"] == k] for k in TQ_NAMES}
    rows = [stats(v[k], f"Core＋Watch・{TQ_NAMES[k]}", n_days, k == "standard") for k in TQ_NAMES]
    for k in ("off", "standard"):
        for lst in ("core", "watch"):
            rows.append(stats(v[k][v[k]["list"] == lst], f"{lst.capitalize()}・{TQ_NAMES[k]}", n_days, False))
    tq = pd.DataFrame(rows)

    fib_picks = fib_picks.assign(date=fib_picks["report_day"])
    fib_all = fib_all.assign(date=fib_all["report_day"])
    rows = [stats(fib_picks, "上位5（来た＋来そう）", n_days, True)]
    for kind in ("来た", "来そう"):
        rows.append(stats(fib_picks[fib_picks["kind"] == kind], f"上位5のうち{kind}", n_days, False))
    for kind in ("来た", "来そう"):
        rows.append(stats(fib_all[fib_all["kind"] == kind], f"全部の{kind}", n_days, False))
    fb = pd.DataFrame(rows)

    off = done_rows(v["off"])
    kept, removed = off[off["tq_standard"]], off[~off["tq_standard"]]
    diff, t = welch(kept["diff"], removed["diff"])
    extra = {
        "effect_standard": effect(v["standard"], v["off"]),
        "kept_vs_removed": {"n_kept": len(kept), "n_removed": len(removed), "kept": kept["diff"].mean(),
                            "removed": removed["diff"].mean(), "diff": diff, "t_welch": t},
        "years": {"off": by_year(v["off"]), "standard": by_year(v["standard"]), "fib": by_year(fib_picks)},
    }
    return tq, fb, extra


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(__doc__)
        return 2
    import json

    out = Path(argv[4])
    out.mkdir(parents=True, exist_ok=True)
    n_days = len(pd.read_csv(argv[1]))
    tq, fb, extra = summarize(pd.read_csv(argv[0]), n_days, pd.read_csv(argv[2]), pd.read_csv(argv[3]))
    tq.to_csv(out / "tq_summary.csv", index=False)
    fb.to_csv(out / "fib_summary.csv", index=False)
    (out / "tq_fib_extra.json").write_text(json.dumps(extra, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(f"日報の日 {n_days} 日")
    for title, df in (("右肩上がりの足切り", tq), ("フィボナッチ23.6%", fb)):
        print(title)
        print(df.round(2).to_string(index=False))
    print(json.dumps(extra, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

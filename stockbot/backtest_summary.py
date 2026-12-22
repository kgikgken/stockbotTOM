"""組み直した枠と前の版の、過去の当てはめのまとめ。

数え方と合格の目安は docs/rebuild_plan_2026-12-23.md（結果を見る前に決めたもの。あとから変えない）。

    python -m stockbot.backtest_summary lists OLD_TQ_PICKS NEW_PICKS DAYS OLD_FIB_PICKS NEW_FIB_PICKS OUTDIR
    python -m stockbot.backtest_summary sh OLD_SH_PICKS NEW_SH_PICKS POOL OUTDIR

OLD_* は前の版（2026-12-22 まで）の候補。OLD_SH_PICKS は backtest_sh の rescore で、120営業日の採点を付けたもの。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import ST_NOFILL, ST_SL, ST_TIME, ST_TP
from .backtest_ideas2 import nw_t

DONE = (ST_TP, ST_SL, ST_TIME)
T_MIN, YEARS_MIN, NW_LAG = 2.0, 5, 1
LONG, NW_LAG_LONG = "_long", 6             # 新天地流の買い候補を120営業日で数えた列と、そのときのラグ（月）
LONG_LAST_DAY = "2025-07-31"               # 120営業日先が、取っておく期間（2026-02〜07）にかからない最後の日報の日


def done_rows(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """買えて終わった候補（同じ日数の TOPIX があるもの）に、差（diff）と日報の月（month）を付ける。"""
    d = df[df[f"status{suffix}"].isin(DONE)].dropna(subset=[f"ret{suffix}", f"topix{suffix}"]).copy()
    d["r"], d["tpx"] = d[f"ret{suffix}"], d[f"topix{suffix}"]
    d["diff"] = d["r"] - d["tpx"]
    d["month"] = d["date"].astype(str).str[:7]
    return d


def verdict(monthly: pd.Series, lag: int = NW_LAG) -> dict:
    """月ごとの値（index は YYYY-MM）から、平均・t 値・プラスの年・合否。"""
    if len(monthly) < 3:
        return {"months": len(monthly), "mean": np.nan, "t": np.nan, "plus_years": 0, "years": 0, "pass": False}
    t = nw_t(monthly.to_numpy(), lag)
    yr = monthly.groupby(monthly.index.str[:4]).sum()
    plus = int((yr > 0).sum())
    return {"months": len(monthly), "mean": float(monthly.mean()), "t": t, "plus_years": plus, "years": len(yr),
            "pass": bool(monthly.mean() > 0 and t >= T_MIN and plus >= YEARS_MIN)}


def stats(df: pd.DataFrame, name: str, n_days: int, judged: bool, suffix: str = "", lag: int = NW_LAG) -> dict:
    """一覧1つ分の成績（日報のルール）。suffix = "_long" なら120営業日の採点。"""
    d = done_rows(df, suffix)
    v = verdict(d.groupby("month")["diff"].mean().sort_index(), lag)
    win = d["r"] > 0
    share = (lambda st: (d[f"status{suffix}"] == st).mean() * 100 if len(d) else np.nan)
    e = df[pd.to_numeric(df["entry"], errors="coerce") > 0]
    rr = (e["tp"] - e["entry"]) / (e["entry"] - e["sl"])
    s = df.dropna(subset=["simple", "topix_simple"])
    return {
        "name": name, "judged": judged, "picks": len(df), "days": df["date"].nunique(),
        "day_share": df["date"].nunique() / n_days * 100 if n_days else np.nan,
        "tp_pct": ((e["tp"] / e["entry"] - 1) * 100).median(), "sl_pct": ((e["sl"] / e["entry"] - 1) * 100).median(),
        "rr": rr.median(),
        "nofill": (df[f"status{suffix}"] == ST_NOFILL).mean() * 100 if len(df) else np.nan, "trades": len(d),
        "ret": d["r"].mean(), "topix": d["tpx"].mean(), "diff_per_trade": d["diff"].mean(),
        "months": v["months"], "diff_monthly": v["mean"], "t": v["t"], "plus_years": v["plus_years"], "years": v["years"],
        "pass": v["pass"] if judged else np.nan,
        "win": win.mean() * 100 if len(d) else np.nan, "avg_win": d.loc[win, "r"].mean(),
        "avg_loss": d.loc[~win, "r"].mean(), "tp": share(ST_TP), "sl": share(ST_SL), "time": share(ST_TIME),
        "hold": d[f"days{suffix}"].mean() if f"days{suffix}" in d else np.nan,
        "simple": s["simple"].mean(), "simple_topix": s["topix_simple"].mean(),
    }


def versus(new: pd.DataFrame, old: pd.DataFrame, suffix: str = "", lag: int = NW_LAG) -> dict:
    """B: 月ごとの（組み直し版の差の平均 − 前の版の差の平均）。両方の候補がある月だけ。"""
    a = done_rows(new, suffix).groupby("month")["diff"].mean()
    b = done_rows(old, suffix).groupby("month")["diff"].mean()
    return verdict((a - b).dropna().sort_index(), lag)


def by_year(df: pd.DataFrame, suffix: str = "") -> dict:
    m = done_rows(df, suffix).groupby("month")["diff"].mean()
    return m.groupby(m.index.str[:4]).sum().round(2).to_dict()


def summarize_lists(old_tq: pd.DataFrame, new: pd.DataFrame, n_days: int, old_fib: pd.DataFrame,
                    new_fib: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    old_cw = old_tq[old_tq["variant"] == "standard"]
    core, watch = new[new["list"] == "core"], new[new["list"] == "watch"]
    old_fib, new_fib = (x.assign(date=x["report_day"]) for x in (old_fib, new_fib))
    table = pd.DataFrame([
        stats(old_cw, "Core＋Watch・前の版", n_days, False),
        stats(core, "Core・組み直し版", n_days, True),
        stats(watch, "Watch・組み直し版（参考: 止まるのを待たずに買った場合）", n_days, False),
        stats(old_fib, "フィボナッチ・前の版（上位5）", n_days, False),
        stats(new_fib, "フィボナッチ・止まった", n_days, True),
    ])
    extra = {
        "versus": {"Core": versus(core, old_cw), "フィボナッチ": versus(new_fib, old_fib)},
        "years": {"Core＋Watch・前の版": by_year(old_cw), "Core・組み直し版": by_year(core),
                  "フィボナッチ・前の版": by_year(old_fib), "フィボナッチ・止まった": by_year(new_fib)},
    }
    return table, extra


def summarize_sh(old: pd.DataFrame, new: pd.DataFrame, n_days: int) -> tuple[pd.DataFrame, dict]:
    def buy(x):
        return x[x["list"] == "sh_buy"]

    def bottom(x):
        return x[x["list"] == "sh_bottom"]

    def early(x):
        return x[x["date"].astype(str) <= LONG_LAST_DAY]

    lb = {"suffix": LONG, "lag": NW_LAG_LONG}
    n_early = int(n_days * 0.95) if n_days else 0      # 参考の割合だけに使う
    table = pd.DataFrame([
        stats(early(buy(old)), "買い候補・前の版（120営業日）", n_early, False, **lb),
        stats(early(buy(new)), "買い候補・組み直し版（120営業日）", n_early, True, **lb),
        stats(buy(old), "買い候補・前の版（20営業日・参考）", n_days, False),
        stats(buy(new), "買い候補・組み直し版（20営業日・参考）", n_days, False),
        stats(bottom(old), "右側・前の版", n_days, False),
        stats(bottom(new), "右側・組み直し版", n_days, True),
    ])
    extra = {
        "versus": {"買い候補（120営業日）": versus(early(buy(new)), early(buy(old)), **lb),
                   "右側": versus(bottom(new), bottom(old)),
                   "買い候補（20営業日・参考）": versus(buy(new), buy(old))},
        "years": {"買い候補・前の版（120）": by_year(early(buy(old)), LONG),
                  "買い候補・組み直し版（120）": by_year(early(buy(new)), LONG),
                  "右側・前の版": by_year(bottom(old)), "右側・組み直し版": by_year(bottom(new))},
    }
    return table, extra


def _write(table: pd.DataFrame, extra: dict, out: Path, name: str, n_days: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{name}_summary.csv", index=False)
    text = json.dumps(extra, ensure_ascii=False, indent=1, default=float)
    (out / f"{name}_extra.json").write_text(text, encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(f"日報の日 {n_days} 日")
    print(table.round(2).T.to_string())
    print(text)


def main(argv: list[str]) -> int:
    if len(argv) == 7 and argv[0] == "lists":
        n_days = len(pd.read_csv(argv[3]))
        table, extra = summarize_lists(pd.read_csv(argv[1]), pd.read_csv(argv[2]), n_days, pd.read_csv(argv[4]),
                                       pd.read_csv(argv[5]))
        _write(table, extra, Path(argv[6]), "rebuild", n_days)
        return 0
    if len(argv) == 5 and argv[0] == "sh":
        n_days = len(pd.read_csv(argv[3]))
        table, extra = summarize_sh(pd.read_csv(argv[1]), pd.read_csv(argv[2]), n_days)
        _write(table, extra, Path(argv[4]), "rebuild_sh", n_days)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

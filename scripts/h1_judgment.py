"""H1 の判定（docs/PREREGISTRATION_H123.md）。**判定は 1 回だけ（§5）。2026-12-10 に実施した。**

判定の手続き（運用の記録の損益を 1 件も計算する前に、2026-12-10 に固定した）:

| 項目 | 内容 | 節 |
| --- | --- | --- |
| 記録の締め | 2026-12-01 の月次確認の時点（`resolved_on <= 2026-12-01`）。件数条件を満たした最初の月次確認日 | §2.3・§3 |
| 母集団 | パターン期の配信記録（`asof >= 2026-09-11`）。キー `ticker` + `asof` + `pattern` で 1 行。データ品質の除外銘柄を落とす | §7.4 |
| 群 | `breakout_h >= edges[4]`（`data/reference/pattern_quantile_edges.json`）が Q5、残りが Q1〜Q4 | §1.2 |
| 損益 | §7.1 の再構成（§1.1・`pattern_exit.simulate_exit` と同一）。目標が先→`target`、撤退が先か同日→`pattern_low`、どちらも無し→`close_h`。目標が無い行・足が無い行は出口が無いので平均から外して件数を出す。打ち切りは母数に入れる | §1.1・§7.1 |
| 判定量 | Δ = mean(Q5) − mean(Q1〜Q4)（`pnl_pct`） | §1.3 |
| 検定 | 行単位の 2 標本（Welch）、両側 α = 0.05、正規近似（§2.3 の必要件数と同じ形） | §2.3・§5 |
| 判定 | p < 0.05 かつ Δ < 0 → 支持。p >= 0.05 → 支持されない（反対の根拠にもしない・§4）。p < 0.05 かつ Δ > 0 → H1 と逆 | §4 |
| 参考（判定に使わない） | 日次の Δ 系列の NW t（ラグ 20）、到達率・撤退率・時間切れ率・勝率・中央値 | §1.3 |

`--post-hoc` は判定の**後**に足した確認（株式分割で価格の尺度がずれた行の影響、T+20 まで
持った場合、同じ日の TOPIX 連動 ETF との差）。**判定には使わない。**

使い方: `python scripts/h1_judgment.py [--counts-only] [--post-hoc]`
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stockbot.validation.layer1 import (  # noqa: E402
    DATA_QUALITY_EXCLUDED_TICKERS, newey_west_mean_t,
)
from stockbot.validation.pattern_strata import N_TESTS_TOTAL as N_TESTS_BEFORE  # noqa: E402

# PREREGISTRATION_H123.md s6: the count goes from 15 to 16 when H1 is judged.
N_TESTS_TOTAL = N_TESTS_BEFORE + 1

CUT = "2026-12-01"
PATTERN_ERA_START = "2026-09-11"
KEY = ["ticker", "asof", "pattern"]
ALPHA = 0.05
NW_LAG = 20
# post-hoc only: an Open[T+1] this far from Close[T] is a split mismatch, not a gap
SPLIT_GAP_LO, SPLIT_GAP_HI = 0.6, 1.6


def p_two_sided(z: float) -> float:
    return float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0)))))


def load_records(daily: Path, cut: str = CUT) -> pd.DataFrame:
    """配信記録と結果付けをキーで結ぶ（§7.1・§7.4）。"""
    dl = []
    for f in sorted(glob.glob(str(daily / "delivered_*_asof*.csv"))):
        if re.search(r"asof(\d{4}-\d{2}-\d{2})", f).group(1) < PATTERN_ERA_START:
            continue  # 19-condition era
        dl.append(pd.read_csv(f, usecols=["delivered_on", *KEY, "close_t", "target",
                                          "pattern_low", "breakout_h"]))
    dl = pd.concat(dl, ignore_index=True)
    dl = dl.sort_values("delivered_on").drop_duplicates(KEY, keep="first")

    oc = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(
        str(daily / "pattern_outcome_*.csv")))], ignore_index=True)
    oc = oc.sort_values(["resolved_on", "delivered_on"]).drop_duplicates(KEY, keep="first")
    m = oc.merge(dl[KEY + ["close_t", "target", "pattern_low", "breakout_h"]],
                 on=KEY, how="left")
    m = m[~m["ticker"].isin(DATA_QUALITY_EXCLUDED_TICKERS)]
    return m[m["resolved_on"] <= cut].copy()


def reconstruct_pnl(m: pd.DataFrame, edge: float) -> pd.DataFrame:
    """§7.1 の損益の再構成と群分け（§1.2）。"""
    out = m.copy()
    tday = pd.to_numeric(out["reached_target_day"], errors="coerce")
    sday = pd.to_numeric(out["broke_stop_day"], errors="coerce")
    entry = pd.to_numeric(out["entry_open"], errors="coerce")
    target = pd.to_numeric(out["target"], errors="coerce")
    ok = (out["n_bars"] > 0) & np.isfinite(entry) & (entry > 0) & np.isfinite(target)
    stop_first = sday.notna() & (tday.isna() | (sday <= tday))  # same day -> stop
    tgt_first = tday.notna() & ~stop_first
    price = np.where(stop_first, out["pattern_low"],
                     np.where(tgt_first, target, out["close_h"]))
    out["exit"] = np.where(stop_first, "stop", np.where(tgt_first, "target", "timeout"))
    out["exit_day"] = np.where(stop_first, sday, np.where(tgt_first, tday, out["n_bars"]))
    out["pnl_pct"] = np.where(ok, (price / entry - 1.0) * 100.0, np.nan)
    out["grp"] = np.where(out["breakout_h"] >= edge, "Q5", "Q1-Q4")
    return out


def welch(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.dropna(), b.dropna()
    delta = float(a.mean() - b.mean())
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = delta / se
    return {"delta": delta, "se": se, "z": z, "p": p_two_sided(z)}


def verdict(delta: float, p: float, alpha: float = ALPHA) -> str:
    if p < alpha and delta < 0:
        return "支持"
    if p < alpha:
        return "H1 と逆"
    return "支持されない"


def describe(g: pd.DataFrame) -> str:
    v = g["pnl_pct"].dropna()
    e = g.loc[g["pnl_pct"].notna(), "exit"]
    return (f"件数 {len(g):5}（出口なし {int(g['pnl_pct'].isna().sum())}・打ち切り "
            f"{int((g['n_bars'] < 20).sum())}・日数 {g['asof'].nunique()}）| 平均 {v.mean():+.2f}% "
            f"σ {v.std(ddof=1):.2f} 中央 {v.median():+.2f}% 勝率 {(v > 0).mean():.1%} | "
            f"到達 {(e == 'target').mean():.1%} 撤退 {(e == 'stop').mean():.1%} "
            f"時間切れ {(e == 'timeout').mean():.1%}")


def daily_delta_nw(m: pd.DataFrame, col: str = "pnl_pct") -> dict:
    daily = m.dropna(subset=[col]).groupby(["asof", "grp"])[col].mean().unstack()
    return newey_west_mean_t((daily["Q5"] - daily["Q1-Q4"]).sort_index()
                             .to_numpy(dtype=float), lag=NW_LAG)


def index_series(daily: Path) -> pd.DataFrame:
    """日次スナップショットの指数（2026-08-24 以降は 1306.T・yf_fetch.INDEX_CANDIDATES）。"""
    idx = pd.concat([pd.read_csv(f).query("ticker == '__IDX__'")
                     for f in sorted(glob.glob(str(daily / "2026-*.csv.gz")))])
    idx = idx.drop_duplicates("date").sort_values("date")
    return idx[idx["date"] >= "2026-08-24"].reset_index(drop=True)


def post_hoc(m: pd.DataFrame, daily: Path) -> None:
    gap = m["entry_open"] / m["close_t"]
    split = (gap < SPLIT_GAP_LO) | (gap > SPLIT_GAP_HI)
    print(f"[事後] 分割で尺度がずれた行 {int(split.sum())}"
          f"（{', '.join(sorted(m.loc[split, 'ticker'].unique()))}）"
          f" 群別 {m.loc[split, 'grp'].value_counts().to_dict()}")
    c = m[~split].copy()
    w = welch(c.loc[c.grp == "Q5", "pnl_pct"], c.loc[c.grp == "Q1-Q4", "pnl_pct"])
    print(f"[事後] その行を除くと Δ {w['delta']:+.2f}pt z {w['z']:+.2f} p {w['p']:.2g}"
          f" NW t {daily_delta_nw(c)['t']:+.2f}")
    c["hold_pct"] = c["ret_h"] * 100.0
    w = welch(c.loc[c.grp == "Q5", "hold_pct"], c.loc[c.grp == "Q1-Q4", "hold_pct"])
    print(f"[事後] T+20 まで持った場合 Δ {w['delta']:+.2f}pt z {w['z']:+.2f} p {w['p']:.2g}")
    idx = index_series(daily)
    pos = {d: i for i, d in enumerate(idx["date"])}

    def ix(asof: str, days: int) -> float:
        i = pos[asof] + 1
        return float(idx.at[i + int(days) - 1, "close"] / idx.at[i, "open"] - 1.0) * 100.0

    c["idx_hold"] = [ix(a, n) for a, n in zip(c["asof"], c["n_bars"])]
    c["idx_reg"] = [ix(a, n) for a, n in zip(c["asof"], c["exit_day"])]
    for name, g in (("全体", c), ("Q5", c[c.grp == "Q5"]), ("Q1〜Q4", c[c.grp == "Q1-Q4"])):
        print(f"[事後] {name:5} {len(g):5} 件 | T+20 保有 {g['hold_pct'].mean():+.2f}% "
              f"指数 {g['idx_hold'].mean():+.2f}% 差 {(g['hold_pct'] - g['idx_hold']).mean():+.2f}pt"
              f"（上回った割合 {((g['hold_pct'] - g['idx_hold']) > 0).mean():.0%}）| 現行基準 "
              f"{g['pnl_pct'].mean():+.2f}% 指数 {g['idx_reg'].mean():+.2f}% 差 "
              f"{(g['pnl_pct'] - g['idx_reg']).mean():+.2f}pt")


def main(argv: list[str]) -> None:
    daily = ROOT / "data" / "daily"
    edge = json.load(open(ROOT / "data/reference/pattern_quantile_edges.json"))["edges"][4]
    m = reconstruct_pnl(load_records(daily), edge)
    print(f"締め resolved_on <= {CUT} | Q5 の下限 b >= {edge} | 検定数 {N_TESTS_TOTAL}")
    print(m.groupby("grp").size().to_string())
    if "--counts-only" in argv:
        return
    for name in ("Q5", "Q1-Q4"):
        print(f"{name:6} {describe(m[m['grp'] == name])}")
    print(f"全体   {describe(m)}")
    w = welch(m.loc[m.grp == "Q5", "pnl_pct"], m.loc[m.grp == "Q1-Q4", "pnl_pct"])
    print(f"Δ {w['delta']:+.2f}pt SE {w['se']:.2f} z {w['z']:+.2f} p {w['p']:.2g} 95%CI "
          f"[{w['delta'] - 1.96 * w['se']:+.2f}, {w['delta'] + 1.96 * w['se']:+.2f}] "
          f"→ {verdict(w['delta'], w['p'])}")
    nw = daily_delta_nw(m)
    print(f"参考 NW t（日次 Δ・ラグ {NW_LAG}）{nw['t']:+.2f}（{nw['n']} 日）")
    if "--post-hoc" in argv:
        post_hoc(m, daily)


if __name__ == "__main__":
    main(sys.argv[1:])

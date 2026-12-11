"""口座シミュレーションの見本（docs/PREREGISTRATION_ACCOUNT.md §0 の探索に使ったもの）。判定ではない。

`src/stockbot/validation/account_sim.py` を作るときの見本にする。約定の規則・分割の扱い・置き換えの
作り方は、これと同じ結果になること。

- 期間: 判定日 2026-09-11〜2026-12-10 の配信記録だけを使う（`END_ASOF` で固定）。§7 の前向きの
  期間のデータには使わない（前向きの集計は 250 営業日後に 1 回だけ）
- データ: `data/daily/YYYY-MM-DD.csv.gz`（各日の四本値）、`delivered_*.csv`、`data/universe/`
- 分割: 寄り値と前日終値の比が ±35% を超え、1/n（n は整数）の 15% 以内なら分割とみなして、それより
  前の足を割り戻す。説明のつかない飛びはその日以降を欠損にする
- 規則: §2（枠 5・前日終値の評価額の 1/5・翌日寄りで買う・寄り値が目標以上か最安値以下なら買わない・
  目標で指値・最安値で逆指値・窓は寄り値で約定・同じ日に両方なら損切り・20 日目の引け・片道 0.1%）
- 置き換え: §3.1（同じ日のユニバースでリスト外、ATR14 ÷ 終値の 3 分位をそろえ、値幅は終値との比で写す）
- §2 からの違い: 決算の条件なし（リスト外の銘柄の決算日がない）、配信は T の夜に届く前提、
  1 銘柄 1 候補（複数の形があれば 1 行をランダムに選ぶ）、配信のない日は買わない
- 売り方（§8 の一部）: `--rule A`（§2）、`--rule B`（目標に届いても持ち、目標を割ったら売る）、
  `--be`（同値撤退）、`--loss3`（3 日続けて終値が買値未満なら引けで売る）

使い方: `python scripts/account_explore.py [--rule A|B] [--be] [--loss3] [--runs 1000]`
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stockbot.validation.layer1 import (  # noqa: E402
    DATA_QUALITY_EXCLUDED_TICKERS as EXCL, newey_west_mean_t,
)

K, COST, HOLD = 5, 0.001, 20
SEED_S, SEED_P = 20261211, 20261212
START_ASOF, END_ASOF = "2026-09-11", "2026-12-10"
SPLIT_GAP, SPLIT_TOL = 0.35, 0.15


def load_market(daily: Path):
    snap = pd.concat([pd.read_csv(f, usecols=["ticker", "date", "open", "high", "low", "close"])
                      for f in sorted(glob.glob(str(daily / "2026-*.csv.gz")))])
    snap = snap.drop_duplicates(["ticker", "date"])
    cal = sorted(d for d in snap.loc[snap.ticker == "__IDX__", "date"].unique()
                 if "2026-08-24" <= d <= END_ASOF)
    snap = snap[snap.date.isin(cal)]
    p = {c: snap.pivot(index="date", columns="ticker", values=c).reindex(cal)
         for c in ("open", "high", "low", "close")}
    tick = list(p["close"].columns)
    o, h, l, c = (np.array(p[k].to_numpy(float), copy=True) for k in ("open", "high", "low", "close"))
    return cal, tick, o, h, l, c


def split_adjust(o, h, l, c):
    """Infer splits from the opening gap and back-adjust earlier bars (returns new arrays)."""
    o, h, l, c = (x.copy() for x in (o, h, l, c))
    prevc = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
    gap = o / prevc
    factor = np.ones_like(c)
    n = 0
    lo, hi = 1 - SPLIT_GAP, 1 / (1 - SPLIT_GAP)
    for i in range(1, c.shape[0]):
        for j in np.where(np.isfinite(gap[i]) & ((gap[i] < lo) | (gap[i] > hi)))[0]:
            r = gap[i, j]
            k = round(1 / r) if r < 1 else 1 / round(r)
            if k in (0, 1) or abs(r * k - 1) > SPLIT_TOL:
                o[i:, j] = h[i:, j] = l[i:, j] = c[i:, j] = np.nan
                continue
            factor[:i, j] *= k
            n += 1
    return o / factor, h / factor, l / factor, c / factor, n


def atr_pct(h, l, c, n=14):
    prevc = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
    tr = np.fmax(h - l, np.fmax(np.abs(h - prevc), np.abs(l - prevc)))
    return pd.DataFrame(tr).rolling(n, min_periods=n).mean().to_numpy() / c


def load_lists(daily: Path, col: dict, pos_of: dict):
    cols = ["delivered_on", "asof", "ticker", "pattern", "close_t", "target", "pattern_low"]
    dl = pd.concat([pd.read_csv(f, usecols=cols) for f in sorted(glob.glob(str(daily / "delivered_*_asof*.csv")))
                    if START_ASOF <= re.search(r"asof(\d{4}-\d{2}-\d{2})", f).group(1) <= END_ASOF])
    dl = dl.sort_values("delivered_on").drop_duplicates(["asof", "ticker", "pattern"])
    dl = dl[~dl.ticker.isin(EXCL) & dl.target.notna() & dl.ticker.isin(list(col))
            & dl["asof"].isin(list(pos_of))]
    lists = {}
    for a, g in dl.groupby("asof"):
        lists[pos_of[a]] = {col[t]: list(zip(gg.target / gg.close_t, gg.pattern_low / gg.close_t))
                            for t, gg in g.groupby("ticker")}
    return lists


def build_pools(lists, cal, col, atrp, c):
    ufiles = sorted(glob.glob(str(ROOT / "data" / "universe" / "universe_*.csv")))
    udates = [re.search(r"universe_(\d{4}-\d{2}-\d{2})", f).group(1) for f in ufiles]
    pools, terc = {}, {}
    for i, d in lists.items():
        k = max(j for j, u in enumerate(udates) if u <= cal[i])
        u = pd.read_csv(ufiles[k], usecols=["ticker", "passes"])
        u = [col[t] for t in u.loc[u.passes.astype(str).str.lower() == "true", "ticker"]
             if t in col and t not in EXCL]
        u = np.array([j for j in u if np.isfinite(atrp[i, j]) and np.isfinite(c[i, j])])
        cuts = np.quantile(atrp[i, u], [1 / 3, 2 / 3])

        def tau(j):
            return int(np.searchsorted(cuts, atrp[i, j])) if np.isfinite(atrp[i, j]) else 1
        pools[i] = [np.array([j for j in u if j not in d and tau(j) == q]) for q in range(3)]
        terc[i] = {j: tau(j) for j in d}
    return pools, terc


def placebo_lists(lists, pools, terc, rng):
    out = {}
    for i, d in lists.items():
        m = {}
        for q in range(3):
            cs = [j for j in d if terc[i][j] == q]
            pool = pools[i][q]
            if cs and len(pool):
                for j, r in zip(cs, rng.choice(pool, size=len(cs), replace=len(cs) > len(pool))):
                    m[int(r)] = d[j]
        out[i] = m
    return out


def simulate(px, first, last, daylists, rng, rule="A", be=False, loss3=False, log=None):
    """One account. px = (O, H, L, C). Returns NAV from `first` to `last` (1.0 at the start)."""
    O, H, L, C = px
    cash, nav_prev = 1.0, 1.0
    pos, pending = [], []
    nav = np.full(last - first + 1, np.nan)
    # position: [col, shares, target, stop, days, cost_basis, buy_price, last, reached, be_on, below]

    def sell(p, price, kind, days):
        nonlocal cash
        cash += p[1] * price * (1 - COST)
        if log is not None:
            log.append((kind, price * (1 - COST) / p[5] - 1, days))

    def stop_of(p):
        if rule == "B" and p[8]:
            return p[2], "trail"
        if p[9] and p[6] > p[3]:
            return p[6], "be"
        return p[3], "stop"

    for i in range(first, last + 1):
        keep = []
        for p in pos:  # at the open, for earlier buys
            o = O[i, p[0]]
            if np.isfinite(o):
                s, kind = stop_of(p)
                if o < s:
                    sell(p, o, kind, p[4] + 1); continue
                if not p[8] and o >= p[2]:
                    if rule == "A":
                        sell(p, o, "target", p[4] + 1); continue
                    p[8] = True  # B: reached at the open, the floor is active today
            keep.append(p)
        pos = keep
        for j, tgt, stp in pending:  # buys at the open
            o = O[i, j]
            if not np.isfinite(o) or o >= tgt or o <= stp:
                continue
            spend = min(cash, nav_prev / K)
            if spend <= 0:
                continue
            cash -= spend
            pos.append([j, spend / (o * (1 + COST)), tgt, stp, 0, o * (1 + COST), o, o, False, False, 0])
        pending = []
        keep = []
        for p in pos:  # intraday, then the close
            h, l, cl = H[i, p[0]], L[i, p[0]], C[i, p[0]]
            p[4] += 1
            s, kind = stop_of(p)
            if np.isfinite(l) and l < s:
                sell(p, s, kind, p[4]); continue
            if not p[8] and np.isfinite(h) and h > p[2]:
                if rule == "A":
                    sell(p, p[2], "target", p[4]); continue
                p[8] = True  # B: the floor starts tomorrow
            if np.isfinite(cl):
                p[7] = cl
                if be and cl > p[6]:
                    p[9] = True
                if loss3:
                    p[10] = p[10] + 1 if cl < p[6] else 0
                    if p[10] >= 3:
                        sell(p, cl, "loss3", p[4]); continue
            if p[4] >= HOLD and not (rule == "B" and p[8]):
                sell(p, p[7], "time", p[4]); continue
            keep.append(p)
        pos = keep
        nav_prev = cash + sum(p[1] * p[7] for p in pos)
        nav[i - first] = nav_prev
        d = daylists.get(i)
        if d:
            held = {p[0] for p in pos}
            cands = [j for j in d if j not in held and np.isfinite(C[i, j])]
            free = K - len(pos)
            if free > 0 and cands:
                for k in rng.choice(len(cands), size=min(free, len(cands)), replace=False):
                    j = cands[k]
                    up, dn = d[j][rng.integers(len(d[j]))]
                    pending.append((j, C[i, j] * up, C[i, j] * dn))
    if log is not None:
        for p in pos:
            log.append(("open_end", p[7] * (1 - COST) / p[5] - 1, p[4]))
    return nav


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["A", "B"], default="A")
    ap.add_argument("--be", action="store_true")
    ap.add_argument("--loss3", action="store_true")
    ap.add_argument("--runs", type=int, default=1000)
    a = ap.parse_args(argv)
    daily = ROOT / "data" / "daily"
    cal, tick, o, h, l, c = load_market(daily)
    o, h, l, c, n_split = split_adjust(o, h, l, c)
    col = {t: j for j, t in enumerate(tick)}
    pos_of = {d: i for i, d in enumerate(cal)}
    atrp = atr_pct(h, l, c)
    lists = load_lists(daily, col, pos_of)
    pools, terc = build_pools(lists, cal, col, atrp, c)
    first, last = min(lists), len(cal) - 1
    rs, rp = np.random.default_rng(SEED_S), np.random.default_rng(SEED_P)
    kw = {"rule": a.rule, "be": a.be, "loss3": a.loss3}
    log = []
    ns = np.array([simulate((o, h, l, c), first, last, lists, rs, log=log, **kw) for _ in range(a.runs)])
    npb = np.array([simulate((o, h, l, c), first, last, placebo_lists(lists, pools, terc, rp), rp, **kw)
                    for _ in range(a.runs)])
    j = col["__IDX__"]
    etf = c[last, j] / o[first + 1, j] - 1
    ret = lambda n: n[:, 1:] / n[:, :-1] - 1  # noqa: E731
    dt = ret(ns).mean(0) - ret(npb).mean(0)
    nw = newey_west_mean_t(dt, lag=20)
    ts, tp = ns[:, -1] - 1, npb[:, -1] - 1
    lg = pd.DataFrame(log, columns=["exit", "pnl", "days"])
    print(f"{cal[first]}..{cal[last]} ({last - first + 1} 日) | 分割の補正 {n_split} | 規則 {kw}")
    print(f"口座 中央値 {np.median(ts)*100:+.2f}% | 置き換え {np.median(tp)*100:+.2f}% | "
          f"TOPIX ETF {etf*100:+.2f}% | 日次の差 NW t {nw['t']:+.2f}（探索）")
    print("出口: " + " | ".join(f"{k} {len(g)/len(lg):.0%} 平均 {g.pnl.mean()*100:+.1f}%"
                                for k, g in lg.groupby("exit")))


if __name__ == "__main__":
    main(sys.argv[1:])

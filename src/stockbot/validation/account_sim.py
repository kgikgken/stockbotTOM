"""口座シミュレーション（docs/PREREGISTRATION_ACCOUNT.md §2・§3.1・§5・§8）。

LINE の成立リストから、限られた枠で買って目標で売る口座を動かし、同じルール・同じ値幅で
**リスト外の銘柄**を売買した口座（置き換え口座）と比べる。

見本は `scripts/account_explore.py`（§0 の探索に使ったもの）。同じ入力を与えたとき同じ結果に
なることを `tests/test_account_sim.py` で固定している。

入力の形:

- `Market`: 営業日 × 銘柄の四本値（分割は調整済み）
- 成立リスト `lists`: `{日の位置: {銘柄の列: [Cand, ...]}}`。dict の並びが LINE の並び
  （`pick="order"` のときに使う）。1 銘柄に複数の形があれば `Cand` が複数並ぶ
- `Cand`: 判定日の終値に対する比（目標・最安値・ネックライン）とパターン名。
  比で持つので、置き換え銘柄にも分割の前後にも同じ形で当てられる（§3.1）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional

import numpy as np
import pandas as pd

from .layer1 import newey_west_mean_t

TRADING_DAYS_PER_YEAR = 245
NW_LAG = 20
ALPHA = 0.05
SPLIT_GAP = 0.35     # 寄り値と前日終値の比がこれより大きく動いたら分割を疑う
SPLIT_TOL = 0.15     # 1/n からのずれの許容


class Cand(NamedTuple):
    up: float        # target / close_t
    down: float      # pattern_low / close_t
    neck: float      # neckline / close_t
    pattern: str


@dataclass(frozen=True)
class Rules:
    """§2 の売買ルール。既定値が判定に使うルール（§5）。ほかは §8 の併記用。"""
    slots: int = 5
    cost: float = 0.001                 # 片道
    hold: int = 20                      # 目標に届く前の期限（営業日）
    exit: str = "target"                # target（§2）/ trail（目標を割ったら売る）/ ma5
    stop: str = "pattern_low"           # pattern_low（§2）/ neckline
    breakeven: bool = False             # 終値が買値を上回った翌日から損切りを買値へ
    loss3: bool = False                 # 3 日続けて終値が買値未満なら引けで売る
    pick: str = "random"                # random（§2）/ order（LINE の並び）

    def __post_init__(self):
        if self.exit not in ("target", "trail", "ma5"):
            raise ValueError(f"exit: {self.exit}")
        if self.stop not in ("pattern_low", "neckline"):
            raise ValueError(f"stop: {self.stop}")
        if self.pick not in ("random", "order"):
            raise ValueError(f"pick: {self.pick}")


PRIMARY = Rules()


@dataclass
class Market:
    dates: List[str]
    tickers: List[str]
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    col: Dict[str, int] = field(init=False)
    ma5: np.ndarray = field(init=False)

    def __post_init__(self):
        self.col = {t: j for j, t in enumerate(self.tickers)}
        self.ma5 = pd.DataFrame(self.c).rolling(5, min_periods=5).mean().to_numpy()


# ------------------------------------------------------------------ data prep
def split_adjust(o, h, l, c):
    """寄りの飛びから分割を推定して、それより前の足を割り戻す（新しい配列を返す）。

    **生の日足を日ごとに保存したデータ（配信のスナップショット）用。** 寄り値と前日終値の比が
    ±35% を超え、1/n（n は整数）から 15% 以内なら分割とみなす。説明のつかない飛びは、
    その日以降を欠損にする。調整済みの保存データ（store）には使わない。
    戻り値: (o, h, l, c, 推定した分割の数)
    """
    o, h, l, c = (np.array(x, dtype=float, copy=True) for x in (o, h, l, c))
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


def atr_pct(h, l, c, n: int = 14, method: str = "wilder") -> np.ndarray:
    """ATR(n) ÷ 終値。

    - wilder: 検出と同じ `features.indicators.atr_wilder` を、各銘柄の**足のある日だけ**に
      当てる（検出行の `atr_t` と同じ値。§7 の前向きの確認に使う）
    - sma: TR の単純平均（§0 の探索の見本と同じ）
    """
    if method == "sma":
        prevc = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
        tr = np.fmax(h - l, np.fmax(np.abs(h - prevc), np.abs(l - prevc)))
        atr = pd.DataFrame(tr).rolling(n, min_periods=n).mean().to_numpy()
    elif method == "wilder":
        from ..features.indicators import atr_wilder
        atr = np.full(np.shape(c), np.nan)
        for j in range(atr.shape[1]):
            ok = np.isfinite(h[:, j]) & np.isfinite(l[:, j]) & np.isfinite(c[:, j])
            if ok.sum() <= n:
                continue
            atr[ok, j] = atr_wilder(pd.Series(h[ok, j]), pd.Series(l[ok, j]),
                                    pd.Series(c[ok, j]), n).to_numpy(dtype=float)
    else:
        raise ValueError(method)
    return atr / c


def build_pools(lists, universe_by_day: Dict[int, np.ndarray], atrp: np.ndarray, c: np.ndarray):
    """§3.1 の置き換えに使う銘柄の池。日ごとに、ユニバースのうちリスト外の銘柄を
    ATR ÷ 終値の 3 分位に分ける。戻り値: (pools[日][分位] = 列の配列, terc[日][候補の列] = 分位)

    分位の境界はその日のユニバース（ATR と終値がある銘柄）の 1/3・2/3 点。ATR が無い候補は
    真ん中の分位に入れる。"""
    pools, terc = {}, {}
    for i, d in lists.items():
        u = np.asarray(universe_by_day.get(i, []), dtype=int)
        u = u[np.isfinite(atrp[i, u]) & np.isfinite(c[i, u])] if len(u) else u
        if len(u) == 0:
            pools[i], terc[i] = [np.array([], dtype=int)] * 3, {j: 1 for j in d}
            continue
        cuts = np.quantile(atrp[i, u], [1 / 3, 2 / 3])
        q_u = np.searchsorted(cuts, atrp[i, u])
        outside = ~np.isin(u, np.fromiter(d.keys(), dtype=int, count=len(d)))
        pools[i] = [u[outside & (q_u == q)] for q in range(3)]
        terc[i] = {j: int(np.searchsorted(cuts, atrp[i, j])) if np.isfinite(atrp[i, j]) else 1
                   for j in d}
    return pools, terc


def placebo_lists(lists, pools, terc, rng, keep_order: bool = False):
    """§3.1 の置き換えリスト。候補 1 つごとに、同じ日・同じ分位のリスト外の銘柄を割り当て、
    候補の比（目標・最安値・ネックライン）をそのまま写す。

    keep_order=True なら置き換えリストを元のリストと同じ並びにする（§8 の LINE の並び順で
    選ぶ口座用）。乱数の引き方は変わらない。"""
    out = {}
    for i, d in lists.items():
        pairs = {}
        for q in range(3):
            cs = [j for j in d if terc[i][j] == q]
            pool = pools[i][q]
            if cs and len(pool):
                for j, r in zip(cs, rng.choice(pool, size=len(cs), replace=len(cs) > len(pool))):
                    pairs[j] = int(r)
        m = {}
        for j in (d if keep_order else pairs):
            if j in pairs:
                m[pairs[j]] = d[j]
        out[i] = m
    return out


# ------------------------------------------------------------------ simulation
def simulate(m: Market, lists, rules: Rules, rng, first: int, last: int,
             log: Optional[list] = None, skips: Optional[dict] = None) -> np.ndarray:
    """1 つの口座。first の引けで選び、翌営業日の寄りから売買する。last の引けまでの
    評価額（first = 1.0）を返す。last で残った保有はその日の終値で評価する。

    log には (出口, 損益の比, 保有日数, パターン, 損益分岐の勝率) を足す。
    skips には買わなかった理由の件数を足す（target / stop / nan）。
    """
    O, H, L, C, MA5 = m.o, m.h, m.l, m.c, m.ma5
    K, cost, hold = rules.slots, rules.cost, rules.hold
    keep_after_target = rules.exit in ("trail", "ma5")
    cash, nav_prev = 1.0, 1.0
    pos: list = []
    pending: list = []
    nav = np.full(last - first + 1, np.nan)
    # position: [col, shares, target, stop, days, basis, buy, last, reached, be_on, below, pattern, be]

    def sell(p, price, kind, days):
        nonlocal cash
        cash += p[1] * price * (1 - cost)
        if log is not None:
            log.append((kind, price * (1 - cost) / p[5] - 1, days, p[11], p[12]))

    def stop_of(p):
        if rules.exit == "trail" and p[8]:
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
                    sell(p, o, kind, p[4] + 1)
                    continue
                if not p[8] and o >= p[2]:
                    if not keep_after_target:
                        sell(p, o, "target", p[4] + 1)
                        continue
                    p[8] = True
            keep.append(p)
        pos = keep
        for j, tgt, stp, pat in pending:  # buys at the open
            o = O[i, j]
            if not np.isfinite(o) or o >= tgt or o <= stp:
                if skips is not None:
                    why = "nan" if not np.isfinite(o) else ("target" if o >= tgt else "stop")
                    skips[why] = skips.get(why, 0) + 1
                continue
            spend = min(cash, nav_prev / K)
            if spend <= 0:
                continue
            cash -= spend
            be = (1 - stp / o) / ((tgt / o - 1) + (1 - stp / o))
            pos.append([j, spend / (o * (1 + cost)), tgt, stp, 0, o * (1 + cost), o, o,
                        False, False, 0, pat, be])
        pending = []
        keep = []
        for p in pos:  # intraday, then the close
            h, lo, cl = H[i, p[0]], L[i, p[0]], C[i, p[0]]
            p[4] += 1
            s, kind = stop_of(p)
            if np.isfinite(lo) and lo < s:
                sell(p, s, kind, p[4])
                continue
            if not p[8] and np.isfinite(h) and h > p[2]:
                if not keep_after_target:
                    sell(p, p[2], "target", p[4])
                    continue
                p[8] = True
            if np.isfinite(cl):
                p[7] = cl
                if rules.breakeven and cl > p[6]:
                    p[9] = True
                if rules.loss3:
                    p[10] = p[10] + 1 if cl < p[6] else 0
                    if p[10] >= 3:
                        sell(p, cl, "loss3", p[4])
                        continue
                if rules.exit == "ma5" and p[8] and np.isfinite(MA5[i, p[0]]) and cl < MA5[i, p[0]]:
                    sell(p, cl, "ma5", p[4])
                    continue
            if hold and p[4] >= hold and not (keep_after_target and p[8]):
                sell(p, p[7], "time", p[4])
                continue
            keep.append(p)
        pos = keep
        nav_prev = cash + sum(p[1] * p[7] for p in pos)
        nav[i - first] = nav_prev
        d = lists.get(i)
        if d:  # picks on the last day are never filled; kept so the random draws match the reference
            held = {p[0] for p in pos}
            cands = [j for j in d if j not in held and np.isfinite(C[i, j])]
            free = K - len(pos)
            if free > 0 and cands:
                if rules.pick == "random":
                    picks = [(cands[k], d[cands[k]][rng.integers(len(d[cands[k]]))])
                             for k in rng.choice(len(cands), size=min(free, len(cands)), replace=False)]
                else:
                    picks = [(j, d[j][0]) for j in cands[:free]]
                for j, cd in picks:
                    stop_ratio = cd.neck if rules.stop == "neckline" else cd.down
                    pending.append((j, C[i, j] * cd.up, C[i, j] * stop_ratio, cd.pattern))
    if log is not None:
        for p in pos:
            log.append(("open_end", p[7] * (1 - cost) / p[5] - 1, p[4], p[11], p[12]))
    return nav


def run_mc(m: Market, lists, pools, terc, rules: Rules, runs: int, first: int, last: int,
           seed_s: int, seed_p: int, with_log: bool = True, log_placebo: bool = False) -> dict:
    """本番の口座と置き換え口座をそれぞれ runs 回。乱数の種は固定（§2）。

    LINE の並び順で選ぶとき（pick="order"）は本番の口座に乱数が入らないので 1 回だけ動かして
    runs 回ぶん並べる（log と skips も 1 回ぶん）。置き換え口座は毎回割り当てを引き直す。
    log_placebo=True なら置き換え口座の売買も記録する（乱数の引き方は変わらない）。"""
    rs, rp = np.random.default_rng(seed_s), np.random.default_rng(seed_p)
    log: list = [] if with_log else None
    skips: dict = {}
    if rules.pick == "order":
        one = simulate(m, lists, rules, rs, first, last, log, skips)
        navs_s = np.tile(one, (runs, 1))
    else:
        navs_s = np.array([simulate(m, lists, rules, rs, first, last, log, skips)
                           for _ in range(runs)])
    keep = rules.pick == "order"
    log_p: list = [] if log_placebo else None
    skips_p: dict = {}
    navs_p = np.array([simulate(m, placebo_lists(lists, pools, terc, rp, keep), rules, rp,
                                first, last, log_p, skips_p if log_placebo else None)
                       for _ in range(runs)])
    return {"strategy": navs_s, "placebo": navs_p, "log": log, "skips": skips,
            "placebo_log": log_p, "placebo_skips": skips_p if log_placebo else None,
            "strategy_runs": 1 if rules.pick == "order" else runs}


# ------------------------------------------------------------------ statistics
def daily_returns(navs: np.ndarray) -> np.ndarray:
    return navs[:, 1:] / navs[:, :-1] - 1


def daily_diff(navs_s: np.ndarray, navs_p: np.ndarray) -> np.ndarray:
    """§5 の判定量の系列 d_t（本番の日次リターンの平均 − 置き換えの日次リターンの平均）。"""
    return daily_returns(navs_s).mean(0) - daily_returns(navs_p).mean(0)


def verdict1(d: np.ndarray, lag: int = NW_LAG, alpha: float = ALPHA) -> dict:
    nw = newey_west_mean_t(d, lag=lag)
    ok = bool(np.isfinite(nw["t"]) and nw["mean"] > 0 and nw["p"] < alpha)
    return {**nw, "verdict": "情報あり" if ok else "情報なし"}


def annualized(total_return: float, n_days: int) -> float:
    if n_days <= 0:
        return float("nan")
    return float((1 + total_return) ** (TRADING_DAYS_PER_YEAR / n_days) - 1)


def max_drawdown(nav: np.ndarray) -> float:
    peak = np.maximum.accumulate(nav)
    return float(np.min(nav / peak - 1))


def yearly_returns(nav: np.ndarray, dates: List[str]) -> Dict[str, float]:
    """評価額の系列から暦年ごとのリターン（年の最後の営業日どうし。最初の年は初日から）。"""
    s = pd.Series(nav, index=pd.to_datetime(dates))
    ends = s.groupby(s.index.year).last()
    prev = ends.shift(1)
    prev.iloc[0] = s.iloc[0]
    return {str(y): float(v) for y, v in (ends / prev - 1).items()}


def trade_table(log: list) -> pd.DataFrame:
    return pd.DataFrame(log, columns=["exit", "pnl", "days", "pattern", "be"])

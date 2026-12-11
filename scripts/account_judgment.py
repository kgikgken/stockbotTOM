"""口座の判定（docs/PREREGISTRATION_ACCOUNT.md §5・§8）と前向きの確認（§7）。

使い方:

- `python scripts/account_judgment.py` —— **空運転（既定）**。件数とデータの点検だけを出す。
  口座の成績・d_t・TOPIX の成績は計算しない（§9「判定の前に d_t の平均を見た」に触れない）
- `python scripts/account_judgment.py --judge` —— §5 の判定と §8 の表。**1 回だけ。**
  `data/account/judgment.json` があれば何もしない。結果は文書の末尾に追記する
- `python scripts/account_judgment.py --forward` —— §7 の前向きの確認。判定日 2026-12-11 からの
  配信記録が 250 営業日に達するまでは何もしない。**1 回だけ**（`data/account/forward.json`）

入力:

- `data/account/`（`cli account-replay` がまとめた成立リストとユニバース。§4・§10-2）
- `data/store/`（四本値。再生と同じ保存データ。東証の休業日の足は使わない）
- `1306.T`（TOPIX 連動 ETF。§3.2。yfinance から取る。調整なしの終値 —— 口座の側も配当を
  入れていないのでそろえる）
- `data/account/exclude.csv`（あれば。列 ticker, reason）—— 点検でデータ不良が見つかった銘柄を、
  判定の前に両方の口座から外す（§9。理由と件数を文書に書いてから）

ネットワークは `1306.T` の取得にだけ使う（取れなければ `--judge` は判定せずに止まる）。
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stockbot.validation import account_replay as ar  # noqa: E402
from stockbot.validation import account_sim as acc  # noqa: E402
from stockbot.validation.layer1 import DATA_QUALITY_EXCLUDED_TICKERS as EXCL  # noqa: E402

DOC = ROOT / "docs" / "PREREGISTRATION_ACCOUNT.md"
RUNS = 1000
SEED_S, SEED_P = 20261211, 20261212        # §2（§0 の探索と同じ）
ETF = "1306.T"
FORWARD_START = "2026-12-11"               # §7。§0 の探索は判定日 2026-12-10 まで
FORWARD_DAYS = 250
MIN_PATTERN_TRADES = 30                    # §8 のパターン別: 1 回あたりこれ未満は件数だけ

# §8（判定に使わない）
VARIANTS = [
    ("枠 3", acc.Rules(slots=3)),
    ("枠 10", acc.Rules(slots=10)),
    ("期限 40 営業日", acc.Rules(hold=40)),
    ("LINE の並び順で選ぶ", acc.Rules(pick="order")),
    ("同値撤退＋3 日含み損", acc.Rules(breakeven=True, loss3=True)),
    ("5 日線", acc.Rules(exit="ma5")),
    ("ネックラインで損切り", acc.Rules(stop="neckline")),
]


# ------------------------------------------------------------------ inputs
@dataclass
class Inputs:
    market: acc.Market
    lists: Dict[int, Dict[int, list]]
    pools: dict
    terc: dict
    universe_by_day: Dict[int, np.ndarray]
    first: int
    last: int
    notes: List[str]


def market_from_long(prices: pd.DataFrame, days: pd.DatetimeIndex, tickers: List[str]) -> acc.Market:
    """縦持ちの四本値（ticker, date, open, high, low, close）を、日 × 銘柄の配列にする。

    足の無い日は NaN。store は (ticker, date) で一意なので、位置を引いて直接書き込む
    （pivot より軽い。全期間・全銘柄で 1 GB ほど少なく済む）。"""
    days = pd.DatetimeIndex(days)
    di = days.get_indexer(pd.DatetimeIndex(prices["date"]))
    ti = pd.Index(list(tickers)).get_indexer(prices["ticker"])
    ok = (di >= 0) & (ti >= 0)
    di, ti = di[ok], ti[ok]
    arrays = []
    for k in ("open", "high", "low", "close"):
        a = np.full((len(days), len(tickers)), np.nan)
        a[di, ti] = prices[k].to_numpy(dtype=float)[ok]
        arrays.append(a)
    return acc.Market([f"{d:%Y-%m-%d}" for d in days], list(tickers), *arrays)


def build_lists(rows: pd.DataFrame, pos_of: Dict[pd.Timestamp, int], col: Dict[str, int]):
    """成立の行 → `{日: {列: [Cand, ...]}}`。並びは LINE と同じ売買代金の降順（§8 の並び順用）。

    目標のない行（ペナント）・終値や最安値が無い行・データ品質で除外した銘柄は入れない（§2）。"""
    r = rows[np.isfinite(rows["target"].astype(float)) & np.isfinite(rows["pattern_low"].astype(float))
             & (rows["close_t"].astype(float) > 0) & ~rows["ticker"].isin(EXCL)
             & rows["ticker"].isin(list(col)) & rows["date"].isin(list(pos_of))]
    r = r.assign(_adv=r["adv_jpy"].astype(float).fillna(-1.0))
    r = r.sort_values(["date", "_adv", "ticker"], ascending=[True, False, True], kind="mergesort")
    lists: Dict[int, Dict[int, list]] = {}
    for x in r.itertuples(index=False):
        d = lists.setdefault(pos_of[x.date], {})
        d.setdefault(col[x.ticker], []).append(
            acc.Cand(x.target / x.close_t, x.pattern_low / x.close_t, x.neckline / x.close_t,
                     str(x.pattern)))
    return lists


def load_exclusions(account_dir: Path) -> Dict[str, str]:
    """§9 のデータ不良の除外（`exclude.csv`。無ければ空）。"""
    p = Path(account_dir) / "exclude.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype=str).fillna("")
    return dict(zip(df["ticker"].str.strip(), df.get("reason", pd.Series("", index=df.index))))


def build_inputs(rows: pd.DataFrame, univ: pd.DataFrame, days: pd.DataFrame,
                 prices: pd.DataFrame, exclude: Optional[Dict[str, str]] = None) -> Inputs:
    """§4 の入力から口座の計算に要るものを作る（成績は計算しない）。

    exclude の銘柄は成立リストからもユニバース（置き換えの池）からも外す（§9）。"""
    if exclude:
        rows = rows[~rows["ticker"].isin(list(exclude))]
        univ = univ[~univ["ticker"].isin(list(exclude))]
    dates = pd.DatetimeIndex(days["date"]).sort_values()
    pos_of = {d: i for i, d in enumerate(dates)}
    tickers = sorted(set(univ["ticker"].astype(str)) | set(rows["ticker"].astype(str)))
    m = market_from_long(prices, dates, tickers)
    lists = build_lists(rows, pos_of, m.col)

    u = univ[univ["ticker"].isin(m.col) & univ["date"].isin(pos_of)]
    di = u["date"].map(pos_of).to_numpy(dtype=int)
    ci = u["ticker"].map(m.col).to_numpy(dtype=int)
    atrp = np.full(m.c.shape, np.nan)
    atrp[di, ci] = u["atr_pct"].to_numpy(dtype=float)
    order = np.argsort(di, kind="stable")
    cuts = np.searchsorted(di[order], np.arange(len(dates) + 1))
    # sort once: every day's slice is a view of this one array (slicing a fresh ci[order]
    # per day would keep a full copy alive for every day, about 40 GB at full size)
    ci_sorted = ci[order]
    ubd = {i: ci_sorted[cuts[i]:cuts[i + 1]] for i in range(len(dates))}
    pools, terc = acc.build_pools(lists, ubd, atrp, m.c)
    notes = [f"除外（§9）: {t} {r}" for t, r in sorted((exclude or {}).items())]
    return Inputs(m, lists, pools, terc, ubd, 0, len(dates) - 1, notes)


# ------------------------------------------------------------------ data
def load_store_prices(store_dir: Path) -> pd.DataFrame:
    from stockbot.data.store import OhlcvStore
    df = OhlcvStore(store_dir, store_dir / "_unused_daily").load()
    return df[["ticker", "date", "open", "high", "low", "close"]]


def fetch_etf(start: str, end: str) -> Optional[pd.Series]:
    """`1306.T` の終値（調整なし）。取れなければ None。"""
    try:
        import yfinance as yf  # lazy: tests and dry runs without network do not need it
        df = yf.download(ETF, start=start, end=(pd.Timestamp(end) + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                         auto_adjust=False, progress=False, actions=False)
    except Exception as e:  # noqa: BLE001
        print(f"[account] {ETF} を取得できない: {type(e).__name__}: {e}")
        return None
    if df is None or len(df) == 0:
        print(f"[account] {ETF} を取得できない: 0 行")
        return None
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    return close.dropna().astype(float)


def etf_on(days: pd.DatetimeIndex, etf: pd.Series) -> np.ndarray:
    """日付軸にそろえた終値（無い日は直前の値）。"""
    return etf.reindex(etf.index.union(days)).ffill().reindex(days).to_numpy(dtype=float)


# ------------------------------------------------------------------ dry run
def check_report(inp: Inputs, rows: pd.DataFrame, univ: pd.DataFrame, days: pd.DataFrame,
                 meta: dict, etf: Optional[pd.Series], holidays: pd.DatetimeIndex,
                 jumps_table: Optional[pd.DataFrame] = None) -> List[str]:
    """件数とデータの点検（§9 で見てよいもの）。**損益・リターンは出さない。**"""
    m = inp.market
    dates = pd.DatetimeIndex(days["date"])
    out = ["## 点検（空運転）", ""]
    out.append(f"- 再生: {meta.get('first_day')}〜{meta.get('last_day')} / {len(dates)}日 / "
               f"成立 {len(rows)}行 / 作成 {meta.get('created_at', '')} / "
               f"store の最終足 {meta.get('store_last_bar', '')}")
    now_hash = ar.source_hash()
    same = "同じ" if meta.get("detector") == now_hash else "**違う（再生し直すこと）**"
    out.append(f"- 検出の実装の指紋: 再生 {meta.get('detector')} / 今 {now_hash}（{same}）")
    cal = ar.calendar_days(dates.min(), dates.max(), holidays)
    replayed = set(dates)
    miss = [d for d in cal if d not in replayed]
    out.append(f"- 東証の営業日 {len(cal)}日のうち再生していない日: {len(miss)}日"
               + (f"（{', '.join(f'{d:%Y-%m-%d}' for d in miss[:30])}"
                  + (" ほか" if len(miss) > 30 else "") + "）" if miss else ""))
    out.append(f"- 落とした休業日・土日の足: {meta.get('dropped_holiday_bars', 'n/a')}本")
    out.append(f"- データ不良で外した銘柄（exclude.csv）: {len(inp.notes)}銘柄")
    out += [f"  - {x}" for x in inp.notes]
    n_pen = int((~np.isfinite(rows["target"].astype(float))).sum())
    n_cand = [len(inp.lists.get(i, {})) for i in range(len(dates))]
    out.append(f"- 候補（目標のある成立の銘柄数）: 1 日平均 {np.mean(n_cand):.1f} / 中央 "
               f"{np.median(n_cand):.0f} / 最大 {max(n_cand)} / 0 件の日 {sum(x == 0 for x in n_cand)}日"
               f"（目標のない行 {n_pen}行は入れない）")
    pc = rows["pattern"].value_counts()
    out.append("- パターン別の行数: " + " / ".join(f"{k} {v}" for k, v in pc.items()))
    if "already_at_target" in rows:
        out.append(f"- 判定日の終値で既に目標以上の行: {int(rows['already_at_target'].astype(bool).sum())}行")
    us = days["n_universe"].to_numpy()
    out.append(f"- ユニバース: 1 日 最小 {us.min()} / 中央 {np.median(us):.0f} / 最大 {us.max()}銘柄 / "
               f"ATR が無い {int((~np.isfinite(univ['atr_pct'].astype(float))).sum())}件")
    sizes = np.array([[len(inp.pools[i][q]) for q in range(3)] for i in inp.lists])
    if len(sizes):
        empty = sum(1 for i in inp.lists for q in range(3)
                    if any(inp.terc[i][j] == q for j in inp.lists[i]) and len(inp.pools[i][q]) == 0)
        out.append(f"- 置き換えの池（分位ごと）: 最小 {sizes.min()} / 中央 {np.median(sizes):.0f}銘柄 / "
                   f"候補があるのに池が空の日・分位: {empty}")
    # prices
    cand = [(i, j) for i, d in inp.lists.items() for j in d]
    if cand:
        ii, jj = np.array(cand).T
        nxt = np.minimum(ii + 1, len(dates) - 1)
        out.append(f"- 候補の判定日の終値が store にある割合 {np.isfinite(m.c[ii, jj]).mean():.1%} / "
                   f"翌営業日の寄り値がある割合 {np.isfinite(m.o[nxt, jj]).mean():.1%}")
        rr = rows[rows["date"].isin(dates) & rows["ticker"].isin(m.col)]
        di = rr["date"].map({d: i for i, d in enumerate(dates)}).to_numpy(dtype=int)
        cj = rr["ticker"].map(m.col).to_numpy(dtype=int)
        ratio = m.c[di, cj] / rr["close_t"].to_numpy(dtype=float)
        bad = np.isfinite(ratio) & (np.abs(ratio - 1) > 0.005)
        out.append(f"- 成立の行の終値と store の終値が 0.5% 以上ずれる行: {int(bad.sum())}行"
                   "（再生のあとで store が分割で書き換わった銘柄。比で持つので売買には影響しない）")
    out += jump_report(inp, jumps_table)
    if etf is None:
        out.append(f"- {ETF}: 取得できなかった")
    else:
        e = etf.reindex(dates)
        out.append(f"- {ETF}: {etf.index.min():%Y-%m-%d}〜{etf.index.max():%Y-%m-%d} / "
                   f"再生の日のうち終値がある割合 {e.notna().mean():.1%}")
    out.append("")
    return out


HOLD_LOOKBACK = 40  # §8 の最長の期限。これより前に候補・ユニバースにいなければ、その足では持っていない


def jumps(m: acc.Market) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """寄り値か終値が前日終値から ±35% を超えて動いた足（東証の値幅制限では、ユニバースの
    株価帯 200 円以上でここまで動くことはまず無い。未調整の分割・データの壊れの疑い）。
    戻り値: (日, 列, 寄り/前日終値, 終値/前日終値)"""
    prevc = np.vstack([np.full((1, m.c.shape[1]), np.nan), m.c[:-1]])
    lo, hi = 1 - acc.SPLIT_GAP, 1 / (1 - acc.SPLIT_GAP)
    with np.errstate(divide="ignore", invalid="ignore"):
        go, gc = m.o / prevc, m.c / prevc
    bad = (np.isfinite(go) & ((go < lo) | (go > hi))) | (np.isfinite(gc) & ((gc < lo) | (gc > hi)))
    bi, bj = np.nonzero(bad)
    return bi, bj, go[bi, bj], gc[bi, bj]


def exposure(inp: Inputs, lookback: int = HOLD_LOOKBACK) -> tuple[np.ndarray, np.ndarray]:
    """各日・各列について、直前 lookback 営業日のうちに (候補だった, ユニバースにいた) か。"""
    shape = inp.market.c.shape
    in_c, in_u = np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=np.int32)
    for i, d in inp.lists.items():
        in_c[i, list(d)] = 1
    for i, u in inp.universe_by_day.items():
        in_u[i, u] = 1
    out = []
    for a in (in_c, in_u):
        cum = np.vstack([np.zeros((1, shape[1]), dtype=np.int64), np.cumsum(a, axis=0)])
        idx = np.arange(shape[0])
        win = cum[idx] - cum[np.maximum(idx - lookback, 0)]   # days i-lookback .. i-1
        out.append(win > 0)
    return out[0], out[1]


JUMP_COLS = ["ticker", "date", "open_ratio", "close_ratio", "prev_close", "candidate_40d",
             "universe_40d"]


def jump_table(inp: Inputs) -> pd.DataFrame:
    """§9 の点検: ±35% を超える足と、その足で口座が持っていた可能性（`jumps.csv` に残す）。"""
    m = inp.market
    bi, bj, go, gc = jumps(m)
    held_c, held_u = exposure(inp)
    prev = np.where(bi > 0, m.c[np.maximum(bi - 1, 0), bj], np.nan)
    return pd.DataFrame({"ticker": [m.tickers[j] for j in bj], "date": [m.dates[i] for i in bi],
                         "open_ratio": go, "close_ratio": gc, "prev_close": prev,
                         "candidate_40d": held_c[bi, bj], "universe_40d": held_u[bi, bj]},
                        columns=JUMP_COLS)


def jump_report(inp: Inputs, table: Optional[pd.DataFrame] = None) -> List[str]:
    """§9 の点検の表示。持っていた可能性のある足はすべて出し、ほかは件数だけ。"""
    j = jump_table(inp) if table is None else table
    hc, hu = j["candidate_40d"].to_numpy(bool), j["universe_40d"].to_numpy(bool)
    out = [f"- 寄り値か終値が前日終値から ±35% を超えて動いた足（未調整の分割・データの壊れの疑い）: "
           f"{len(j)}本 / {j['ticker'].nunique()}銘柄（一覧は data/account/jumps.csv）",
           f"  - 直前 {HOLD_LOOKBACK} 営業日に候補だった銘柄の足 {int(hc.sum())}本 / "
           f"ユニバースにいた（置き換えで持ちうる）銘柄の足 {int(hu.sum())}本 / "
           f"どちらでもない（持っていない）足 {int((~hc & ~hu).sum())}本"]
    for x in j[hc | hu].itertuples(index=False):
        out.append(f"  - {x.ticker} {x.date} 寄り/前日終値 {x.open_ratio:.3f} 終値/前日終値 "
                   f"{x.close_ratio:.3f} 前日終値 {x.prev_close:,.1f} "
                   f"{'候補' if x.candidate_40d else ''}{'・' if x.candidate_40d and x.universe_40d else ''}"
                   f"{'ユニバース' if x.universe_40d else ''}")
    return out


# ------------------------------------------------------------------ judgment
def pct(x: float, digits: int = 2) -> str:
    return "n/a" if not np.isfinite(x) else f"{x * 100:+.{digits}f}%"


def summarize(res: dict, n_days: int) -> dict:
    s, p = res["strategy"], res["placebo"]
    d = acc.daily_diff(s, p)
    v = acc.verdict1(d)
    ts, tp = s[:, -1] - 1, p[:, -1] - 1
    return {"strategy_median": float(np.median(ts)), "placebo_median": float(np.median(tp)),
            "strategy_annual": acc.annualized(float(np.median(ts)), n_days),
            "placebo_annual": acc.annualized(float(np.median(tp)), n_days),
            "d_mean": float(v["mean"]), "d_mean_20": float(v["mean"]) * 20, "t": float(v["t"]),
            "p": float(v["p"]), "verdict1": v["verdict"],
            "mdd_median": float(np.median([acc.max_drawdown(x) for x in s]))}


def trade_stats(res: dict) -> dict:
    t = acc.trade_table(res["log"] or [])
    n_runs = res.get("strategy_runs", len(res["strategy"]))
    out = {"trades_per_run": len(t) / n_runs if n_runs else float("nan")}
    if len(t):
        out["pnl_mean"] = float(t["pnl"].mean())
        out["days_mean"] = float(t["days"].mean())
        out["exits"] = {k: float(v) for k, v in t["exit"].value_counts(normalize=True).items()}
        ts = t[t["exit"].isin(["target", "stop"])]
        out["target_first"] = float((ts["exit"] == "target").mean()) if len(ts) else float("nan")
        out["breakeven_mean"] = float(ts["be"].mean()) if len(ts) else float("nan")
        pats = {}
        for name, g in t.groupby("pattern"):
            per_run = len(g) / n_runs
            item = {"trades_per_run": per_run}
            if per_run >= MIN_PATTERN_TRADES:
                item.update(pnl_mean=float(g["pnl"].mean()),
                            target_share=float((g["exit"] == "target").mean()))
            pats[str(name)] = item
        out["patterns"] = pats
    out["skips_per_run"] = {k: v / n_runs for k, v in (res.get("skips") or {}).items()}
    return out


PNL_EDGES = [-np.inf, -0.20, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.20, np.inf]
EXIT_NAMES = {"target": "目標に到達", "stop": "損切り", "time": "期限で手じまい",
              "be": "同値撤退", "loss3": "3 日含み損", "ma5": "5 日線割れ", "trail": "目標割れ",
              "open_end": "期末で評価"}


def trade_detail(log: Optional[list], n_runs: int) -> dict:
    """図に使う売買の内訳（§8 の併記。判定には使わない）。件数は 1 回あたり。

    exits[出口] = {件数, 割合, 平均損益, 中央値, プラスの割合, 損益の分布（PNL_EDGES の区間ごとの件数）}"""
    t = acc.trade_table(log or [])
    out: dict = {"n_runs": n_runs, "trades_per_run": len(t) / n_runs if n_runs else float("nan"),
                 "pnl_edges": [float(x) for x in PNL_EDGES], "exits": {}}
    if len(t) == 0:
        return out
    pnl = t["pnl"].to_numpy(dtype=float)
    out.update(win_rate=float((pnl > 0).mean()), pnl_mean=float(pnl.mean()),
               pnl_median=float(np.median(pnl)),
               mean_win=float(pnl[pnl > 0].mean()) if (pnl > 0).any() else float("nan"),
               mean_loss=float(pnl[pnl <= 0].mean()) if (pnl <= 0).any() else float("nan"),
               hist=(np.histogram(pnl, bins=PNL_EDGES)[0] / n_runs).tolist(),
               days_hist={int(k): float(v / n_runs) for k, v in t["days"].value_counts().sort_index().items()})
    for name, g in t.groupby("exit", sort=False):
        x = g["pnl"].to_numpy(dtype=float)
        out["exits"][str(name)] = {
            "label": EXIT_NAMES.get(str(name), str(name)), "per_run": len(g) / n_runs,
            "share": len(g) / len(t), "pnl_mean": float(x.mean()), "pnl_median": float(np.median(x)),
            "win_rate": float((x > 0).mean()), "days_mean": float(g["days"].mean()),
            "hist": (np.histogram(x, bins=PNL_EDGES)[0] / n_runs).tolist()}
    return out


def nav_curves(res: dict, dates: List[str], etf_nav: np.ndarray, step: int = 5) -> dict:
    """口座の評価額の推移（5 営業日ごと。各日の 10%・50%・90% 点）と 1306.T。"""
    idx = list(range(0, len(dates), step))
    if idx[-1] != len(dates) - 1:
        idx.append(len(dates) - 1)
    out = {"dates": [dates[i] for i in idx], "etf": [float(etf_nav[i]) for i in idx]}
    for k in ("strategy", "placebo"):
        q = np.quantile(res[k][:, idx], [0.1, 0.5, 0.9], axis=0)
        out[k] = {"p10": q[0].tolist(), "p50": q[1].tolist(), "p90": q[2].tolist()}
    return out


def yearly(navs: np.ndarray, dates: List[str]) -> Dict[str, float]:
    ys = [acc.yearly_returns(x, dates) for x in navs]
    return {y: float(np.median([r[y] for r in ys])) for y in ys[0]}


def judge(inp: Inputs, etf: pd.Series, runs: int = RUNS, log=print) -> dict:
    """§5 の判定（規則は §2 のまま）と §8 の表。"""
    m, first, last = inp.market, inp.first, inp.last
    n_days = last - first
    dates = m.dates[first:last + 1]
    t0 = time.monotonic()
    main = acc.run_mc(m, inp.lists, inp.pools, inp.terc, acc.PRIMARY, runs, first, last,
                      SEED_S, SEED_P, log_placebo=True)
    log(f"[account] 本番の規則: {time.monotonic() - t0:.0f}秒")
    e = etf_on(pd.DatetimeIndex(dates), etf)
    etf_total = e[-1] / e[0] * (1 - acc.PRIMARY.cost) / (1 + acc.PRIMARY.cost) - 1
    s = summarize(main, n_days)
    etf_annual = acc.annualized(float(etf_total), n_days)
    verdict2 = "実用あり（保留）" if s["strategy_annual"] > etf_annual else "実用なし"
    result = {"period": [dates[0], dates[-1]], "n_days": n_days, "runs": runs,
              "seeds": [SEED_S, SEED_P], "main": s, "trades": trade_stats(main),
              "etf": {"total": float(etf_total), "annual": etf_annual,
                      "mdd": acc.max_drawdown(e / e[0])},
              "verdict2": verdict2,
              "yearly": {"strategy": yearly(main["strategy"], dates),
                         "placebo": yearly(main["placebo"], dates),
                         "etf": acc.yearly_returns(e / e[0], dates)},
              "detail": {"strategy": trade_detail(main["log"], runs),
                         "placebo": trade_detail(main["placebo_log"], runs),
                         "placebo_skips_per_run": {k: v / runs for k, v in
                                                   (main["placebo_skips"] or {}).items()}},
              "curves": nav_curves(main, dates, e / e[0]),
              "variants": {}}
    del main
    for name, rules in VARIANTS:
        t1 = time.monotonic()
        r = acc.run_mc(m, inp.lists, inp.pools, inp.terc, rules, runs, first, last, SEED_S, SEED_P)
        result["variants"][name] = {**summarize(r, n_days), "trades": trade_stats(r)}
        log(f"[account] §8 {name}: {time.monotonic() - t1:.0f}秒")
    return result


def judgment_markdown(res: dict, today: str) -> List[str]:
    s, t, e = res["main"], res["trades"], res["etf"]
    out = [f"## 11. 判定の記録（{today}）", "",
           f"期間 {res['period'][0]}〜{res['period'][1]}（日次の差 {res['n_days']}日）、"
           f"各 {res['runs']} 回、乱数の種 {res['seeds'][0]}・{res['seeds'][1]}。"
           "`scripts/account_judgment.py --judge` の出力をそのまま貼る。", "",
           "### 11.1 判定（§5）", "",
           "| | 値 |", "| --- | ---: |",
           f"| 本番の口座（中央値・期間通算） | {pct(s['strategy_median'])} |",
           f"| 置き換え口座（中央値・期間通算） | {pct(s['placebo_median'])} |",
           f"| d_t の平均（20 営業日あたり） | {pct(s['d_mean_20'], 3)} |",
           f"| NW t（ラグ 20） | {s['t']:+.2f} |",
           f"| p（両側） | {s['p']:.4f} |",
           f"| **判定1** | **{s['verdict1']}** |",
           f"| 本番の口座の年率（中央値） | {pct(s['strategy_annual'])} |",
           f"| `1306.T` の年率 | {pct(e['annual'])} |",
           f"| **判定2** | **{res['verdict2']}** |", "",
           "### 11.2 併記（§8。判定に使わない）", "",
           "| 規則 | 口座（中央値） | 置き換え（中央値） | 口座の年率 | d_t（20 日あたり） | NW t | "
           "最大 DD（中央値） | 1 回の平均損益 | 平均保有日数 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rows = [("§2（判定の規則）", {**s, "trades": t})] + list(res["variants"].items())
    for name, v in rows:
        tr = v["trades"]
        out.append(f"| {name} | {pct(v['strategy_median'])} | {pct(v['placebo_median'])} | "
                   f"{pct(v['strategy_annual'])} | {pct(v['d_mean_20'], 3)} | {v['t']:+.2f} | "
                   f"{pct(v['mdd_median'], 1)} | {pct(tr.get('pnl_mean', np.nan))} | "
                   f"{tr.get('days_mean', float('nan')):.1f} |")
    out += ["", f"`1306.T`: 期間通算 {pct(e['total'])}、最大 DD {pct(e['mdd'], 1)}", "",
            "年ごと（中央値の口座・置き換え・`1306.T`）:", "",
            "| 年 | 口座 | 置き換え | 1306.T |", "| --- | ---: | ---: | ---: |"]
    y = res["yearly"]
    for k in y["strategy"]:
        out.append(f"| {k} | {pct(y['strategy'][k], 1)} | {pct(y['placebo'][k], 1)} | "
                   f"{pct(y['etf'].get(k, float('nan')), 1)} |")
    ex = t.get("exits", {})
    ds, dp = res["detail"]["strategy"], res["detail"]["placebo"]
    out += ["", "出口の内訳（§2 の規則。1 回あたり。本番の口座 / 置き換え口座）:", "",
            "| 出口 | 件数 | 割合 | 平均損益 | プラスの割合 |", "| --- | ---: | ---: | ---: | ---: |"]
    for k in sorted(set(ds.get("exits", {})) | set(dp.get("exits", {})),
                    key=lambda k: -ds.get("exits", {}).get(k, {}).get("per_run", 0)):
        a, b = ds.get("exits", {}).get(k, {}), dp.get("exits", {}).get(k, {})
        out.append(f"| {EXIT_NAMES.get(k, k)} | {a.get('per_run', 0):.0f} / {b.get('per_run', 0):.0f} | "
                   f"{a.get('share', 0):.1%} / {b.get('share', 0):.1%} | "
                   f"{pct(a.get('pnl_mean', np.nan))} / {pct(b.get('pnl_mean', np.nan))} | "
                   f"{a.get('win_rate', np.nan):.1%} / {b.get('win_rate', np.nan):.1%} |")
    out.append(f"| 全体 | {ds.get('trades_per_run', 0):.0f} / {dp.get('trades_per_run', 0):.0f} | ― | "
               f"{pct(ds.get('pnl_mean', np.nan))} / {pct(dp.get('pnl_mean', np.nan))} | "
               f"{ds.get('win_rate', np.nan):.1%} / {dp.get('win_rate', np.nan):.1%} |")
    out += ["", "§2 の規則の売買（全回の平均）:", "",
            f"- 1 回あたりの売買 {t['trades_per_run']:.0f} 件、1 件の平均損益 {pct(t.get('pnl_mean', np.nan))}、"
            f"平均保有 {t.get('days_mean', float('nan')):.1f} 日",
            "- 出口: " + " / ".join(f"{k} {v:.1%}" for k, v in ex.items()),
            f"- 目標に先に届いた割合（目標か損切りで終わった売買のうち） {t.get('target_first', float('nan')):.1%}"
            f" / 損益分岐の勝率の平均 {t.get('breakeven_mean', float('nan')):.1%}",
            "- 買わなかった回数（1 回あたり）: " + " / ".join(
                f"{k} {v:.0f}" for k, v in t.get("skips_per_run", {}).items())
            + "（target = 寄り値が目標以上、stop = 寄り値が最安値以下、nan = 寄り値なし）", "",
            "パターン別（§2 の規則。1 回あたり "
            f"{MIN_PATTERN_TRADES} 件未満は件数だけ）:", "",
            "| パターン | 1 回あたりの件数 | 平均損益 | 目標で終わった割合 |", "| --- | ---: | ---: | ---: |"]
    for k, v in sorted(t.get("patterns", {}).items(), key=lambda kv: -kv[1]["trades_per_run"]):
        out.append(f"| {k} | {v['trades_per_run']:.1f} | {pct(v.get('pnl_mean', np.nan))} | "
                   + (f"{v['target_share']:.1%} |" if "target_share" in v else "― |"))
    out.append("")
    return out


# ------------------------------------------------------------------ forward (§7)
def load_live(root: Path, start_asof: str, holidays: pd.DatetimeIndex) -> Optional[Inputs]:
    """§7: 配信記録から口座の入力を作る（§0 の探索と同じ作り方。四本値は日々のスナップショット
    なので分割は寄りの飛びから推定して割り戻す）。"""
    daily = root / "data" / "daily"
    snaps = sorted(f for f in glob.glob(str(daily / "20*-*-*.csv.gz")))
    if not snaps:
        return None
    snap = pd.concat([pd.read_csv(f, usecols=["ticker", "date", "open", "high", "low", "close"])
                      for f in snaps]).drop_duplicates(["ticker", "date"], keep="last")
    snap["date"] = pd.to_datetime(snap["date"])
    files = [f for f in sorted(glob.glob(str(daily / "delivered_*_asof*.csv")))
             if re.search(r"asof(\d{4}-\d{2}-\d{2})", f).group(1) >= start_asof]
    if not files:
        return None
    cols = ["delivered_on", "asof", "ticker", "pattern", "close_t", "target", "pattern_low",
            "neckline", "adv_jpy"]
    dl = pd.concat([pd.read_csv(f, usecols=cols) for f in files])
    dl = dl.sort_values("delivered_on", kind="mergesort").drop_duplicates(["asof", "ticker", "pattern"])
    dl["asof"] = pd.to_datetime(dl["asof"])
    last = dl["asof"].max()
    cal = ar.calendar_days(snap["date"].min(), last, holidays)
    cnt = snap.groupby("date").size().reindex(cal).fillna(0)
    cal = cal[(cnt >= 0.5 * cnt.median()).to_numpy()]
    tickers = sorted(set(snap["ticker"]) - {"__IDX__"})
    m0 = market_from_long(snap, cal, tickers)
    o, h, l, c, _ = acc.split_adjust(m0.o, m0.h, m0.l, m0.c)
    m = acc.Market(m0.dates, m0.tickers, o, h, l, c)
    pos_of = {d: i for i, d in enumerate(cal)}
    rows = dl.rename(columns={"asof": "date"})
    lists = build_lists(rows, pos_of, m.col)
    atrp = acc.atr_pct(m.h, m.l, m.c)
    ufiles = sorted(glob.glob(str(root / "data" / "universe" / "universe_*.csv")))
    udates = [re.search(r"universe_(\d{4}-\d{2}-\d{2})", f).group(1) for f in ufiles]
    ubd = {}
    for i in lists:
        k = max((n for n, u in enumerate(udates) if u <= m.dates[i]), default=None)
        if k is None:
            continue
        u = pd.read_csv(ufiles[k], usecols=["ticker", "passes"])
        ok = u.loc[u["passes"].astype(str).str.lower() == "true", "ticker"]
        ubd[i] = np.array([m.col[t] for t in ok if t in m.col and t not in EXCL], dtype=int)
    pools, terc = acc.build_pools(lists, ubd, atrp, m.c)
    first = pos_of.get(pd.Timestamp(start_asof), min(lists) if lists else 0)
    return Inputs(m, lists, pools, terc, ubd, first, len(cal) - 1,
                  [f"判定日 {start_asof}〜{last:%Y-%m-%d}"])


def forward(root: Path, holidays: pd.DatetimeIndex, runs: int = RUNS, log=print) -> Optional[dict]:
    inp = load_live(root, FORWARD_START, holidays)
    if inp is None:
        log("[account] §7: 配信記録が無い")
        return None
    elapsed = len(ar.calendar_days(pd.Timestamp(FORWARD_START), pd.Timestamp(inp.market.dates[-1]),
                                   holidays))
    if elapsed < FORWARD_DAYS:
        log(f"[account] §7: {FORWARD_START} から {elapsed} 営業日。{FORWARD_DAYS} 営業日に達するまで計算しない")
        return None
    r = acc.run_mc(inp.market, inp.lists, inp.pools, inp.terc, acc.PRIMARY, runs,
                   inp.first, inp.last, SEED_S, SEED_P, with_log=False)
    s = summarize(r, inp.last - inp.first)
    revoke = s["d_mean"] < 0 and s["p"] < acc.ALPHA
    return {"period": [inp.market.dates[inp.first], inp.market.dates[inp.last]],
            "elapsed_days": elapsed, "main": s,
            "verdict": "§5 の結論を取り消す" if revoke else "§5 の結論を取り消さない"}


# ------------------------------------------------------------------ main
def append_doc(lines: List[str]) -> None:
    text = DOC.read_text(encoding="utf-8").rstrip("\n") + "\n\n" + "\n".join(lines).rstrip("\n") + "\n"
    DOC.write_text(text, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--judge", action="store_true", help="§5 の判定と §8 の表（1 回だけ）")
    g.add_argument("--forward", action="store_true", help="§7 の前向きの確認（1 回だけ）")
    ap.add_argument("--account-dir", default=str(ROOT / "data" / "account"))
    ap.add_argument("--store-dir", default=str(ROOT / "data" / "store"))
    ap.add_argument("--runs", type=int, default=RUNS)
    args = ap.parse_args(argv)
    account_dir = Path(args.account_dir)
    holidays = ar.load_holidays()
    today = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d")

    if args.forward:
        marker = account_dir / "forward.json"
        if marker.exists():
            print(f"[account] §7 は確認済み（{marker}）。2 回目はしない")
            return 1
        res = forward(ROOT, holidays, args.runs)
        if res is None:
            return 0
        marker.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        s = res["main"]
        lines = [f"## 12. 前向きの確認の記録（{today}）", "",
                 f"判定日 {res['period'][0]}〜{res['period'][1]}（{res['elapsed_days']} 営業日）。",
                 f"本番 {pct(s['strategy_median'])} / 置き換え {pct(s['placebo_median'])} / "
                 f"d_t（20 日あたり） {pct(s['d_mean_20'], 3)} / NW t {s['t']:+.2f} / p {s['p']:.4f}",
                 f"**{res['verdict']}**"]
        append_doc(lines)
        print("\n".join(lines))
        return 0

    marker = account_dir / "judgment.json"
    if args.judge and marker.exists():
        print(f"[account] 判定済み（{marker}）。§5 の判定は 1 回だけ")
        return 1
    rows, univ, days, meta = ar.load_collected(account_dir)
    prices = load_store_prices(Path(args.store_dir))
    inp = build_inputs(rows, univ, days, prices, load_exclusions(account_dir))
    period = (f"{days['date'].min():%Y-%m-%d}", f"{days['date'].max():%Y-%m-%d}")
    etf = fetch_etf(period[0], period[1])
    jt = jump_table(inp)
    # jumps.csv keeps the list the exclusions were decided from (§10.1); after the
    # exclusions the remaining bars go to a separate file
    name = "jumps_after_exclusion.csv" if inp.notes else "jumps.csv"
    jt.to_csv(account_dir / name, index=False, float_format="%.6g")
    report = check_report(inp, rows, univ, days, meta, etf, holidays, jt)
    print("\n".join(report))
    if not args.judge:
        print("[account] 空運転: 口座の成績と d_t は計算していない（--judge で 1 回だけ）")
        return 0
    if etf is None or not np.isfinite(etf_on(pd.DatetimeIndex(days["date"]), etf)[[0, -1]]).all():
        print(f"[account] {ETF} が無いので判定しない（判定は消費していない）")
        return 1
    if meta.get("detector") != ar.source_hash():
        print("[account] 検出の実装が再生のときと違うので判定しない（再生し直す）")
        return 1
    res = judge(inp, etf, args.runs)
    res["checks"] = report
    marker.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    lines = judgment_markdown(res, today)
    append_doc(lines)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

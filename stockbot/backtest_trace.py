"""ジョセフ・ピオトロスキのやり方（割安株 × Fスコア）を写して、過去で確かめる。ルールは docs/trace_plan_2027-01-01.md
（決算書のデータを取る前に決めたもの）。

GitHub Actions の中で動かす（.github/workflows/trace.yml）:
    python -m stockbot.backtest_trace pilot                                          … 数十通だけ読んで形を見る（要 EDINET_API_KEY）
    python -m stockbot.backtest_trace prices PX.npz                                  … 日足・配当・分割
    python -m stockbot.backtest_trace list LIST.csv.gz                               … 有価証券報告書の一覧（要 EDINET_API_KEY）
    python -m stockbot.backtest_trace targets PX.npz LONG.npz LIST.csv.gz TARGETS.csv.gz
    python -m stockbot.backtest_trace docs TARGETS.csv.gz DOCS.csv.gz 番号 全体の数   … 決算の数字（要 EDINET_API_KEY）
    python -m stockbot.backtest_trace check PX.npz LONG.npz TARGETS.csv.gz DOCSDIR    … 読み取りの確かめ（成績は出さない）
    python -m stockbot.backtest_trace run PX.npz LONG.npz TARGETS.csv.gz DOCSDIR OUTDIR
"""
from __future__ import annotations

import csv
import glob
import gzip
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import edinet
from .backtest import TOPIX_ETF
from .backtest_big import index_series
from .backtest_ideas2 import nw_t

FETCH = ("2016-06-01", "2026-01-31")            # 2026-02〜07 は取っておく期間なので、値は取らない
LIST_SPAN = ("2017-01-04", "2026-01-05")         # EDINET で見られるのは提出から10年
FINANCE = ("銀行業", "証券、商品先物取引業", "保険業", "その他金融業")
LIQUID = 3e7                                     # 20日平均の売買代金（円）
BUY_AFTER, HOLD = 5, 12                          # 決算期末から5か月目に買い、12か月持つ
COST = 0.002                                     # 往復
VALUE_TOP, F_MIN = 0.2, 8
START, SPLIT, END = (2017, 8), (2021, 11), (2026, 1)   # 判定する月（2017-08〜2026-01）と、後半の始まり
EDGE_MIN, YEARS_MIN, T_PASS, NW = 2.0, 5, 2.0, 3
COLS = ("doc", "name", "label", "ctx", "value")


def ym(y: int, m: int) -> int:
    return y * 12 + m - 1


def ym_of(d) -> int:
    t = pd.Timestamp(d)
    return ym(t.year, t.month)


# ==========================================
# 取ってくる（Actions の中で）
# ==========================================

def download_prices(path: str, log=print) -> None:
    import yfinance as yf

    from .data import _one, load_universe

    tickers = load_universe()["ticker"].astype(str).tolist()
    o, c, v, act = {}, {}, {}, []

    def fetch(part, start, end):
        try:
            raw = yf.download(part, start=start, end=end, interval="1d", auto_adjust=False, actions=True, progress=False,
                              group_by="ticker", threads=4)
        except Exception as e:
            log(f"trace: 取得に失敗（{len(part)}銘柄）: {e!r}"[:200])
            return None
        return None if raw is None or raw.empty else raw

    def actions(raw, t, kind, name):
        if (t, kind) in raw.columns:
            s = raw[t][kind].fillna(0)
            act.extend((name, t, str(pd.Timestamp(d).date()), float(x)) for d, x in s[s > 0].items())

    for size in (100, 20):
        missing = [t for t in tickers if t not in c]
        for i in range(0, len(missing), size):
            raw = fetch(missing[i:i + size], *FETCH)
            for t in missing[i:i + size] if raw is not None else []:
                df = _one(raw, t)
                if df is None:
                    continue
                df = df.droplevel(1, axis=1)
                o[t], c[t], v[t] = df["Open"], df["Close"], df["Volume"]
                actions(raw, t, "Dividends", "div")
                actions(raw, t, "Stock Splits", "split")
            time.sleep(1.0)
    got = [t for t in tickers if t in c]
    after = (pd.Timestamp(FETCH[1])).strftime("%Y-%m-%d")
    for i in range(0, len(got), 100):                 # 終わりの日より後は、分割の比率だけ見る（株価は捨てる）
        raw = fetch(got[i:i + 100], after, None)
        for t in got[i:i + 100] if raw is not None else []:
            actions(raw, t, "Stock Splits", "split")
        time.sleep(1.0)
    idx = pd.DatetimeIndex(sorted(set().union(*[set(pd.DatetimeIndex(x.index).normalize()) for x in c.values()])))

    def stack(d):
        cols = {}
        for t in got:
            s = d[t].astype(float)
            s.index = pd.DatetimeIndex(s.index).normalize()
            cols[t] = s[~s.index.duplicated(keep="last")]
        return pd.DataFrame(cols, index=idx).reindex(columns=got).to_numpy(dtype=np.float64)

    act = sorted(set(act))
    np.savez_compressed(path, dates=idx.values.astype("datetime64[D]").astype("int64"), tickers=np.array(got), O=stack(o), C=stack(c),
                        V=stack(v), act_kind=np.array([a[0] for a in act]), act_ticker=np.array([a[1] for a in act]),
                        act_date=np.array([a[2] for a in act], dtype="datetime64[D]").astype("int64"),
                        act_value=np.array([a[3] for a in act], dtype=np.float64))
    log(f"trace: 保存 {path}（{len(idx)} 日 × {len(got)}/{len(tickers)} 銘柄、配当・分割 {len(act)} 件）")


def client(log=print) -> edinet.Client:
    return edinet.Client(os.environ.get("EDINET_API_KEY", ""), log=log)


def download_list(path: str, log=print, cl=None) -> None:
    cl = cl or client(log)
    rows, days, bad = [], 0, []
    for d in pd.bdate_range(*LIST_SPAN):
        try:
            rows += edinet.annual(cl.listing(str(d.date())))
            days += 1
        except edinet.EdinetError as e:
            if "断られた" in str(e):
                raise
            bad.append(str(d.date()))
        if days % 250 == 0:
            log(f"trace: 一覧 {d.date()} まで {len(rows)} 件")
    pd.DataFrame(rows).drop_duplicates("doc").to_csv(path, index=False)
    log(f"trace: 有価証券報告書 {len(rows)} 件（{days} 日分。取れなかった日 {len(bad)}: {bad[:5]}）")


def download_docs(targets: str, path: str, shard: int, n: int, log=print, cl=None, limit_s: float = 5.3 * 3600) -> int:
    """決算の数字を1通ずつ取る。途中までの分があれば続きから。取れなかった数を返す。"""
    docs = pd.read_csv(targets, dtype=str)["doc"].drop_duplicates().tolist()[shard::n]
    done = set()
    if os.path.exists(path):
        done = set(pd.read_csv(path, dtype=str, usecols=["doc"])["doc"])
    todo = [x for x in docs if x not in done]
    log(f"trace: {shard + 1}/{n} 組 {len(docs)} 通（済み {len(docs) - len(todo)}）")
    cl, t0, bad = cl or client(log), time.time(), 0
    new = not os.path.exists(path)
    with gzip.open(path, "at", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        for k, doc in enumerate(todo, 1):
            if time.time() - t0 > limit_s:
                log(f"trace: 時間切れ。残り {len(todo) - k + 1} 通")
                return len(todo) - k + 1 + bad
            try:
                rows = cl.rows(doc)
            except edinet.EdinetError as e:
                if "断られた" in str(e):
                    raise
                bad += 1
                log(f"trace: {doc} 取れない: {e}")
                continue
            w.writerows((doc, *r) for r in rows)
            if k % 200 == 0:
                f.flush()
                log(f"trace: {k}/{len(todo)} 通（{(time.time() - t0) / k:.2f} 秒/通、取れない {bad}）")
    log(f"trace: 終わり {len(todo)} 通（取れない {bad}）")
    return bad


def pilot(log=print, cl=None, days=("2017-06-29", "2021-06-24", "2024-06-25"), each_day: int = 12) -> None:
    """形を見るだけ: 3日分の一覧から、決まった間隔で選んだ会社と有名な会社を読んで、読めた数字を並べる。"""
    cl = cl or client(log)
    for day in days:
        a = edinet.annual(cl.listing(day))
        log(f"== {day} 有価証券報告書 {len(a)} 通")
        pick = a[:: max(1, len(a) // each_day)][:each_day] + [x for x in a if x["ticker"] in {t for t, _ in KNOWN}]
        for x in pick:
            rows = cl.rows(x["doc"])
            d = edinet.fields(rows)
            f = edinet.fscore(d)
            num = {k: (None if d[k] is None else round(d[k] / 1e6)) for k in ("a0", "a2", "ni0", "cfo0", "s0", "gp0", "op0", "ca0", "cl0", "ltd0", "ltd1", "issue", "eq0")}
            log(f"{x['ticker']} {x['fy_end']} {d['std']} 連結{int(d['cons'])} 行{len(rows)} 百万円 {num} 1株純資産 {d['bps0']} 発行済 {d['shares']} "
                f"点 {f['f']} {''.join('-' if f[k] is None else str(f[k]) for k in edinet.ITEMS)}")


# ==========================================
# 株価を月の区切りにする
# ==========================================

class Market:
    """月の区切り（その月の最初の取引日の寄り）ごとの値段・配当・売買代金。"""

    def __init__(self, px: dict, topix: tuple):
        td, to, tc, tdiv = topix
        last = np.datetime64(FETCH[1])
        keep = np.isin(px["dates"], td) & (px["dates"] <= last)
        self.dates = px["dates"][keep]
        self.tickers = px["tickers"]
        self.col = {t: j for j, t in enumerate(self.tickers)}
        self.C, O, V = px["C"][keep], px["O"][keep], np.nan_to_num(px["V"][keep])
        self.CF = pd.DataFrame(self.C).ffill().to_numpy()
        traded = np.isfinite(O) & (V > 0)
        mon = np.array([ym_of(d) for d in self.dates])
        self.months = np.unique(mon)
        self.index = {int(m): i for i, m in enumerate(self.months)}
        self.first = np.searchsorted(mon, self.months)                     # 各月の最初の取引日
        T, N, M = len(self.dates), len(self.tickers), len(self.months)
        self.P = np.full((M + 1, N), np.nan)
        self.E = np.full((M, N), np.nan)
        self.turn = np.full((M, N), np.nan)
        money = np.nan_to_num(self.C) * V
        for i, k in enumerate(self.first):
            before = self.CF[k - 1] if k > 0 else np.full(N, np.nan)
            self.P[i] = np.where(traded[k], O[k], before)
            for q in range(min(k + 4, T - 1), k - 1, -1):                  # 最初の5日のうち、初めて寄り付いた値
                self.E[i] = np.where(traded[q], O[q], self.E[i])
            if k >= 20:
                self.turn[i] = money[k - 20:k].mean(axis=0)
        self.P[M] = self.CF[-1]                                            # 最後は、最後の日の引け
        edge = np.r_[self.dates[self.first], self.dates[-1]]
        self.DIV = np.zeros((M, N))
        self.splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for t, g in pd.DataFrame({"k": px["act_kind"], "t": px["act_ticker"], "d": px["act_date"], "x": px["act_value"]}).groupby("t"):
            j = self.col.get(t)
            if j is None:
                continue
            dv, sp = g[g.k == "div"], g[g.k == "split"]
            for d, x in zip(dv.d.to_numpy().astype("datetime64[D]"), dv.x):
                i = int(np.searchsorted(edge, d, side="left")) - 1         # edge[i] < d ≦ edge[i+1]
                q = int(np.searchsorted(self.dates, d, side="right")) - 1
                if 0 <= i < M and q >= 1 and x <= 0.5 * self.CF[q - 1, j]:  # 株価の半分を超える配当は単位の誤り
                    self.DIV[i, j] += x
            self.splits[t] = (sp.d.to_numpy().astype("datetime64[D]"), sp.x.to_numpy(dtype=float))
        k = np.searchsorted(td, self.dates[self.first])
        p = np.r_[to[k], tc[int(np.searchsorted(td, self.dates[-1]))]]
        dd, da = tdiv[TOPIX_ETF]
        got = np.array([da[(dd > edge[i]) & (dd <= edge[i + 1])].sum() for i in range(M)])
        self.topix = (p[1:] + got) / p[:-1] - 1

    def split_after(self, ticker: str, d) -> float:
        """d より後の分割の積。いまの株数にそろえる係数（yfinance の株価は、後の分割をさかのぼって直してある）。"""
        if ticker not in self.splits:
            return 1.0
        s, x = self.splits[ticker]
        return float(np.prod(x[s > np.datetime64(str(d)[:10])]))

    def close_at(self, ticker: str, d) -> float:
        """d かその前10日以内の終値（分割調整後）。"""
        d = np.datetime64(str(d)[:10])
        k = int(np.searchsorted(self.dates, d, side="right")) - 1
        j = self.col[ticker]
        for q in range(k, max(k - 8, -1), -1):
            if (d - self.dates[q]).astype(int) > 10:
                break
            if np.isfinite(self.C[q, j]):
                return float(self.C[q, j])
        return np.nan


def load_px(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    h = {k: z[k] for k in z.files}
    h["dates"] = h["dates"].astype("datetime64[D]")
    h["act_date"] = h["act_date"].astype("datetime64[D]")
    h["tickers"] = [str(t) for t in h["tickers"]]
    return h


def targets(lst: pd.DataFrame, mk: Market, universe: pd.DataFrame, log=print) -> pd.DataFrame:
    """調べる報告書: 対象の会社が、買う日の前までに出したもので、そのとき売買代金が足りているもの。"""
    sector = dict(zip(universe["ticker"], universe["sector"]))
    lost = {"リストに無い": 0, "金融": 0, "期の長さ": 0, "期間の外": 0, "遅れて提出": 0, "売買代金": 0}
    out = []
    for r in lst.sort_values("submitted").itertuples():
        if r.ticker not in sector or r.ticker not in mk.col:
            lost["リストに無い"] += 1
            continue
        if sector[r.ticker] in FINANCE:
            lost["金融"] += 1
            continue
        days = (pd.Timestamp(r.fy_end) - pd.Timestamp(r.fy_start)).days + 1
        if not 350 <= days <= 380:
            lost["期の長さ"] += 1
            continue
        m = ym_of(r.fy_end) + BUY_AFTER
        i = mk.index.get(m)
        if i is None or m > ym(*END):
            lost["期間の外"] += 1
            continue
        if not str(r.submitted) < str(mk.dates[mk.first[i]]):
            lost["遅れて提出"] += 1
            continue
        if not mk.turn[i, mk.col[r.ticker]] >= LIQUID:
            lost["売買代金"] += 1
            continue
        out.append({"doc": r.doc, "ticker": r.ticker, "sector": sector[r.ticker], "fy_end": r.fy_end, "submitted": r.submitted, "buy": m})
    df = pd.DataFrame(out).drop_duplicates(["ticker", "buy"], keep="first").reset_index(drop=True)
    log(f"trace: 調べる報告書 {len(df)} 通（外した分 {lost}）")
    return df


# ==========================================
# 点数と割安さ
# ==========================================

def load_docs(folder: str) -> dict[str, dict]:
    """書類番号 → 決算の数字。1通分の行は続いているので、1通ずつ読んで数字だけ残す（行をためない）。"""
    out: dict[str, dict] = {}
    for p in sorted(glob.glob(str(Path(folder) / "*.csv.gz"))):
        with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            next(r)
            for doc, g in itertools.groupby(r, key=lambda x: x[0]):
                out.setdefault(doc, edinet.fields([tuple(x[1:5]) for x in g]))
    return out


def table(tg: pd.DataFrame, docs: dict[str, dict], mk: Market) -> pd.DataFrame:
    """報告書1通を1行にして、9項目の点数と割安さ（自己資本 ÷ 時価総額）を付ける。"""
    rows = []
    for r in tg.itertuples():
        base = {"doc": r.doc, "ticker": r.ticker, "sector": r.sector, "fy_end": r.fy_end, "buy": r.buy}
        if r.doc not in docs:
            rows.append({**base, "read": False})
            continue
        d = docs[r.doc]
        f = edinet.fscore(d)
        eq, bps, sh = d["eq0"], d["bps0"], d["shares"]
        n = eq / bps if eq and bps and eq > 0 and bps > 0 else None
        if sh and (n is None or not 0.5 <= n / sh <= 1.02):             # 後の分割で1株の数字だけ直してあるとき
            n = sh
        k = mk.split_after(r.ticker, r.fy_end)
        i = mk.index[r.buy]
        now = mk.CF[mk.first[i] - 1, mk.col[r.ticker]]
        fy = mk.close_at(r.ticker, r.fy_end)
        mc_fy, mc_now = (fy * k * n, now * k * n) if n else (np.nan, np.nan)
        ok = eq is not None and eq > 0
        rows.append({**base, "read": True, **{x: d[x] for x in d if x not in ("sec", "fy_end_doc")}, **f, "n": n,
                     "mc_fy": mc_fy, "mc_now": mc_now, "unit": k * n if n else np.nan,
                     "bm": eq / mc_fy if ok and mc_fy > 0 else np.nan, "bm_now": eq / mc_now if ok and mc_now > 0 else np.nan})
    df = pd.DataFrame(rows)
    for c in df.columns.difference(["doc", "ticker", "sector", "fy_end", "buy", "read", "std", "cons"]):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def cheap(df: pd.DataFrame, col: str = "bm", top: float = VALUE_TOP) -> np.ndarray:
    """割安の上位20%か。比べる相手は、その月までの12か月分（各社の最新の決算）。"""
    flag = np.zeros(len(df), dtype=bool)
    buy, x = df["buy"].to_numpy(), pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    for m in np.unique(buy):
        pool = x[(buy > m - 12) & (buy <= m) & np.isfinite(x)]
        if len(pool) >= 50:
            flag |= (buy == m) & np.isfinite(x) & (x >= np.quantile(pool, 1 - top))
    return flag


# ==========================================
# 成績
# ==========================================

def simulate(ticker, buy, mk: Market, hold: int = HOLD, cost: float = COST) -> tuple[np.ndarray, np.ndarray]:
    """同じ額ずつ買って hold か月持つ。月ごとの成績（手数料後・配当込み）と、持っている銘柄の数。月は mk.months の順。"""
    M = len(mk.months)
    num, den, cnt = np.zeros(M), np.zeros(M), np.zeros(M, dtype=int)
    for t, b in zip(ticker, buy):
        i0, j = mk.index.get(int(b)), mk.col[t]
        if i0 is None or not mk.E[i0, j] > 0:
            continue
        v = 1.0
        for i in range(i0, min(i0 + hold, M)):
            p0 = mk.E[i, j] if i == i0 else mk.P[i, j]
            g = (mk.P[i + 1, j] + mk.DIV[i, j]) / p0
            w = v * g * (1 - cost / 2 if i == i0 else 1) * (1 - cost / 2 if i == i0 + hold - 1 else 1)
            num[i], den[i], cnt[i] = num[i] + w, den[i] + v, cnt[i] + 1
            v = w
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1) - 1, np.nan), cnt


def each(ticker, buy, mk: Market, hold: int = HOLD, cost: float = COST) -> np.ndarray:
    """1銘柄ごとの、1年の成績 − TOPIX（手数料後・配当込み、%）。途中で期間が終わるものは NaN。"""
    out = []
    for t, b in zip(ticker, buy):
        i0, j = mk.index.get(int(b)), mk.col[t]
        if i0 is None or i0 + hold > len(mk.months) or not mk.E[i0, j] > 0:
            out.append(np.nan)
            continue
        v, x = 1.0, 1.0
        for i in range(i0, i0 + hold):
            v *= (mk.P[i + 1, j] + mk.DIV[i, j]) / (mk.E[i, j] if i == i0 else mk.P[i, j])
            x *= 1 + mk.topix[i]
        out.append((v * (1 - cost) - x) * 100)
    return np.array(out)


def stats(r: np.ndarray, mk: Market, bench: np.ndarray | None = None) -> dict:
    """月ごとの成績 r と、比べる相手（無ければ TOPIX）との差。期間は START〜END。"""
    use = (mk.months >= ym(*START)) & (mk.months <= ym(*END))
    b = mk.topix if bench is None else bench
    d, mon, r, b = (r - b)[use] * 100, mk.months[use], r[use], b[use]
    ok = np.isfinite(d)
    d, mon, r, b = d[ok], mon[ok], r[ok], b[ok]
    if len(d) < 12:
        return {"months": len(d)}
    yr = pd.Series(d).groupby((mon - 7) // 12).agg(["sum", "size"])        # 8月〜翌7月を1年にする
    full = yr[yr["size"] == 12]["sum"]
    eq, et = np.cumprod(1 + r), np.cumprod(1 + b)

    def mean(x):
        return float(x.mean()) if len(x) else np.nan

    n = len(d) / 12
    return {"months": len(d), "per_year": d.mean() * 12, "t": nw_t(d, NW), "te": d.std(ddof=1) * np.sqrt(12),
            "win_years": int((full > 0).sum()), "years": len(full), "first": mean(d[mon < ym(*SPLIT)]) * 12,
            "second": mean(d[mon >= ym(*SPLIT)]) * 12, "cagr": (eq[-1] ** (1 / n) - 1) * 100, "cagr_bench": (et[-1] ** (1 / n) - 1) * 100,
            "dd": float((eq / np.maximum.accumulate(eq) - 1).min() * 100), "dd_bench": float((et / np.maximum.accumulate(et) - 1).min() * 100),
            "by_year": {f"{y}/8": round(float(s), 1) for y, s in yr["sum"].items()}}


def slots(cand: pd.DataFrame, order: str, mk: Market, most: int, per_month: int | None = None) -> pd.DataFrame:
    """同時に most 銘柄まで。空きがあれば、その月の候補を order の大きい順に買う。"""
    held: dict[str, int] = {}
    out = []
    for m, g in cand.groupby("buy"):
        held = {t: e for t, e in held.items() if e > m}
        free = most - len(held)
        if per_month is not None:
            free = min(free, per_month)
        for r in g.sort_values([order, "ticker"], ascending=[False, True]).itertuples():
            if free <= 0:
                break
            if r.ticker not in held:
                held[r.ticker] = m + HOLD
                out.append({"ticker": r.ticker, "buy": m})
                free -= 1
    return pd.DataFrame(out, columns=["ticker", "buy"])


def magic(df: pd.DataFrame, mk: Market) -> pd.DataFrame:
    """グリーンブラットの元の公式: 営業利益÷企業価値 と 営業利益÷（正味の運転資本＋有形固定資産）の順位を足す。毎月、各社の最新の決算で。"""
    need = ["op0", "ca0", "cl0", "ppe0", "debt0", "cash0", "unit"]
    d = df.dropna(subset=need)
    d = d[(d.unit > 0)]
    out = []
    for m in range(ym(*START) - 5, ym(*END) + 1):
        i = mk.index.get(m)
        g = d[(d.buy > m - 12) & (d.buy <= m)]
        if i is None or g.empty:
            continue
        j = [mk.col[t] for t in g.ticker]
        k = mk.first[i] - 1
        mc = mk.CF[k, j] * g.unit.to_numpy()
        ev = mc + g.debt0.to_numpy() - g.cash0.to_numpy()
        cap = np.maximum(g.ca0 - g.cl0, 0).to_numpy() + g.ppe0.to_numpy()
        ok = (mk.turn[i, j] >= LIQUID) & (mc >= 5e9) & (ev > 0) & (cap > 0)
        x = pd.DataFrame({"ticker": g.ticker.to_numpy(), "buy": m, "ey": g.op0.to_numpy() / np.where(ev > 0, ev, np.nan),
                          "roc": g.op0.to_numpy() / np.where(cap > 0, cap, np.nan)})[ok]
        x["rank"] = -(x.ey.rank(ascending=False) + x.roc.rank(ascending=False))
        out.append(x.nlargest(60, "rank"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ticker", "buy", "rank"])


def verdict(main: dict, over_cheap: float, over_all: float) -> dict:
    """docs/trace_plan_2027-01-01.md の合格の線。"""
    checks = {
        f"TOPIX との差が年 +{EDGE_MIN:g}% 以上": main["per_year"] >= EDGE_MIN,
        f"{main['years']}年のうち{YEARS_MIN}年以上で勝つ": main["win_years"] >= YEARS_MIN,
        "前半と後半の両方でプラス": main["first"] > 0 and main["second"] > 0,
        "割安の上位20%を全部持つより良い": over_cheap > 0,
        "対象を全部持つより良い": over_all > 0,
    }
    ok = all(checks.values())
    return {"checks": checks, "t": main["t"], "level": "合格" if ok and main["t"] >= T_PASS else "有望" if ok else "不合格"}


KNOWN = {  # 読み取りの確かめ: 公表されている数字（百万円。売上高・営業利益・純利益・総資産）
    ("7974.T", "2021-03-31"): (1758910, 640634, 480376, 2446918), ("8035.T", "2019-03-31"): (1278240, 310571, 248228, 1257627),
    ("7203.T", "2022-03-31"): (31379507, 2995697, 2850110, 67688771), ("9983.T", "2019-08-31"): (2290548, 257636, 162578, 2010558),
    ("4452.T", "2018-12-31"): (1508007, 207703, 153698, 1460986), ("6758.T", "2022-03-31"): (9921513, 1202339, 882178, 30480967),
}


def check(df: pd.DataFrame, log=print) -> None:
    """読み取りの確かめ。成績には触れない。"""
    log(f"報告書 {len(df)} 通・読めた {int(df.read.sum())} 通")
    for (t, e), want in KNOWN.items():
        g = df[(df.ticker == t) & (df.fy_end == e)]
        if g.empty:
            log(f"  {t} {e}: 対象に無い")
            continue
        r = g.iloc[0]
        got = tuple(None if pd.isna(r[c]) else round(r[c] / 1e6) for c in ("s0", "op0", "ni0", "a0"))
        log(f"  {t} {e}: 読んだ値 {got} / 公表 {want} {'○' if got == want else '×'} 割安さ {r.bm:.2f} 点数 {r.f}")
    d = df[df.read].copy()
    d["y"] = [f"{(b - 7) // 12}/8〜" for b in d.buy]
    num = ["a0", "a2", "ni0", "ni1", "cfo0", "s0", "s1", "gp0", "op0", "ca0", "cl0", "ltd0", "issue", "eq0", "bps0", "shares", "n", "bm", "f", *edinet.ITEMS]
    log("欠け（%）\n" + (d.groupby("y")[num].agg(lambda x: x.isna().mean() * 100)).round(1).T.to_string())
    log("会計基準\n" + d.groupby("y")["std"].value_counts().unstack(fill_value=0).to_string())
    log("9項目の1の割合（%）\n" + (d.groupby("y")[list(edinet.ITEMS)].mean() * 100).round(0).to_string())
    log("点数の分布（%）\n" + (d.groupby("y")["f"].value_counts(normalize=True).unstack(fill_value=0) * 100).round(1).to_string())
    d["cheap"] = cheap(d)
    log("割安さの分布\n" + d.groupby("y")["bm"].describe(percentiles=[.2, .5, .8]).round(2).to_string())
    log("数（対象・割安・割安で8点以上・割安で7点以上）\n" + d.groupby("y")[["cheap", "f"]].apply(
        lambda g: pd.Series({"対象": len(g), "割安": int(g.cheap.sum()), "8点以上": int((g.cheap & (g.f >= 8)).sum()),
                             "7点以上": int((g.cheap & (g.f >= 7)).sum())})).to_string())
    dup = d[(d.n / d.shares < 0.5) | (d.n / d.shares > 1.02)]
    log(f"株数の食い違い {len(dup)} 通")


def run(df: pd.DataFrame, mk: Market, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["cheap"] = cheap(df)
    df["cheap_now"] = cheap(df, "bm_now")
    rich = df.assign(liq=[mk.turn[mk.index[b], mk.col[t]] for t, b in zip(df.ticker, df.buy)])
    main = df[df.cheap & (df.f >= F_MIN)]
    main20 = main.assign(key=main.f * 10 + main.bm.clip(upper=9.9))
    net = df.ca0 - df.liab0
    nc = (df.ca0 + 0.7 * df.inv0.fillna(0) - df.liab0) / df.mc_now
    per = df.mc_now / df.ni0.where(df.ni0 > 0)
    sets = {
        "ピオトロスキ（割安×8点以上）": main, "対象を全部": df, "割安を全部": df[df.cheap], "参考: 割安×7点以上": df[df.cheap & (df.f >= 7)],
        "参考: 割安なしで8点以上": df[df.f >= F_MIN], "参考: 割安×3点以下": df[df.cheap & (df.f <= 3)],
        "参考: 割安を直前の株価で": df[df.cheap_now & (df.f >= F_MIN)], "参考: 売買代金3億円以上": main[rich.loc[main.index, "liq"] >= 3e8],
        "参考: 同時に20銘柄まで": slots(main20, "key", mk, 20), "参考: グレアム": df[(net > 0) & (net * 2 / 3 > df.mc_now)],
        "参考: 清原": df[(nc >= 1) & (df.mc_now <= 5e10) & (per <= 10)], "参考: グリーンブラット": slots(magic(df, mk), "rank", mk, 10**6, 3),
    }
    rows, monthly = [], {"month": [f"{m // 12}-{m % 12 + 1:02d}" for m in mk.months], "topix": mk.topix}
    keep = {}
    for name, g in sets.items():
        r, n = simulate(g.ticker, g.buy, mk)
        e = each(g.ticker, g.buy, mk)
        e = e[np.isfinite(e)]
        keep[name] = r
        use = (mk.months >= ym(*START)) & (mk.months <= ym(*END))
        s = stats(r, mk)
        rows.append({"what": name, "picks": len(g), "held": float(np.mean(n[use])), **s, "one_mean": e.mean() if len(e) else np.nan,
                     "one_median": np.median(e) if len(e) else np.nan, "one_win": float((e > 0).mean() * 100) if len(e) else np.nan})
        monthly[name] = r
    s = pd.DataFrame(rows)
    a = "ピオトロスキ（割安×8点以上）"
    over = {k: stats(keep[a], mk, keep[k]) for k in ("割安を全部", "対象を全部")}
    v = verdict(rows[0], over["割安を全部"]["per_year"], over["対象を全部"]["per_year"])
    rng, luck = np.random.default_rng(0), []
    for _ in range(300):
        g = slots(main.assign(key=rng.random(len(main))), "key", mk, 20)
        luck.append(stats(simulate(g.ticker, g.buy, mk)[0], mk)["per_year"])
    pd.DataFrame(monthly).to_csv(out / "trace_months.csv", index=False)
    s.to_csv(out / "trace_summary.csv", index=False)
    cols = ["ticker", "sector", "fy_end", "buy", "std", "bm", "bm_now", "mc_now", "f", *edinet.ITEMS, "cheap"]
    df[cols].round(4).to_csv(out / "trace_scores.csv.gz", index=False)
    pd.DataFrame({"per_year": luck}).to_csv(out / "trace_luck20.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    log(s.drop(columns="by_year").round(2).to_string(index=False))
    for r in rows[:3]:
        log(f"{r['what']} {r['by_year']}")
    for k, x in over.items():
        log(f"ピオトロスキ − {k}: 年 {x['per_year']:+.2f}%（t {x['t']:.2f}、{x['win_years']}/{x['years']} 年）")
    q = np.percentile(luck, [5, 25, 50, 75, 95])
    log("20銘柄を運で選んだとき（300通り）の年の差: " + " / ".join(f"{x:+.1f}%" for x in q) + "（下から5・25・50・75・95%）")
    log("\n判定（ピオトロスキ）")
    for k, ok in v["checks"].items():
        log(f"   {'○' if ok else '×'} {k}")
    log(f"   t 値 {v['t']:.2f}（2.0 以上で合格）\n  → {v['level']}")
    return v


def main(argv: list[str]) -> int:
    from .data import load_universe

    cmd = argv[0] if argv else ""
    if cmd == "pilot" and len(argv) == 1:
        pilot()
    elif cmd == "prices" and len(argv) == 2:
        download_prices(argv[1])
    elif cmd == "list" and len(argv) == 2:
        download_list(argv[1])
    elif cmd == "targets" and len(argv) == 5:
        mk = Market(load_px(argv[1]), index_series(argv[2]))
        targets(pd.read_csv(argv[3], dtype=str), mk, load_universe()).to_csv(argv[4], index=False)
    elif cmd == "docs" and len(argv) == 5:
        left = download_docs(argv[1], argv[2], int(argv[3]), int(argv[4]))
        print(f"trace: 残り {left} 通")
    elif cmd in ("check", "run") and len(argv) == (5 if cmd == "check" else 6):
        mk = Market(load_px(argv[1]), index_series(argv[2]))
        tg = pd.read_csv(argv[3], dtype={"doc": str, "ticker": str, "fy_end": str})
        df = table(tg, load_docs(argv[4]), mk)
        check(df) if cmd == "check" else run(df[df.read], mk, Path(argv[5]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

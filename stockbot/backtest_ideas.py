"""思いつく限りの選び方・買う時期を、まとめて過去で確かめる。ルールは docs/ideas_plan_2026-12-17.md（結果を見る前に決めたもの）。

GitHub Actions の中で動かす（.github/workflows/backtest_ideas.yml）:
    python -m stockbot.backtest_ideas extra EXTRA.npz              … 配当（今の銘柄リスト・TOPIX・業種 ETF）と業種 ETF の日足
    python -m stockbot.backtest_ideas run HIST.npz EXTRA.npz OUTDIR

成績は2通り数える: 株価だけ（決めておいた数え方。これまでの確かめも全部これ）と、配当込み（持っている間に権利落ちした
配当を足す。TOPIX も分配金込み）。高配当の選び方は株価だけだと配当の分だけ不利になるので、配当込みも見る。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import TOPIX_ETF, _download_many, _stack, load, regimes
from .backtest_factors import COST, FIRST_BUY, HOLD, LAST_SELL, factors
from .config import CFG
from .screen import MIN_AVG_TURNOVER

TOP_N = 10
BIG_N = 100
SECTOR_N = 3
SWITCH_COST = 0.1
T_MIN = 3.0
SECTOR_ETFS = list(CFG["topix17"].keys())
STOCK_IDEAS = ("B_all", "B_high52", "B_mom", "B_lowvol", "B_rev", "L_div", "B_div")
SECTOR_IDEAS = {"S_mom1": (20, False), "S_mom3": (60, False), "S_mom6": (120, False), "S_rev1": (20, True)}
TIMING_IDEAS = ("T_ma200", "T_on", "T_not_off", "T_ad")
IDEAS = STOCK_IDEAS + tuple(SECTOR_IDEAS) + TIMING_IDEAS
REFS = ("L_all", "L_high52", "L_mom", "L_lowvol", "L_rev")   # 参考: 前回の4つ（docs/factor_test_plan.md）を配当込みで


# ==========================================
# 追加のデータを取る（Actions の中で）
# ==========================================

def _dividends(tickers: list[str], log=print, period: str = "10y") -> tuple[list, list, list, list]:
    """銘柄ごとの権利落ち日と1株あたりの配当（株式分割は調整済み。終値と同じ物差し）。"""
    import yfinance as yf

    ok, d_t, d_d, d_a = [], [], [], []
    for size in (100, 20):
        okset = set(ok)
        missing = [t for t in tickers if t not in okset]
        for i in range(0, len(missing), size):
            part = missing[i:i + size]
            try:
                raw = yf.download(part, period=period, interval="1d", auto_adjust=False, actions=True,
                                  progress=False, group_by="ticker", threads=4)
            except Exception as e:
                log(f"backtest_ideas: 配当の取得に失敗（{len(part)}銘柄）: {e!r}"[:200])
                continue
            if raw is None or raw.empty or not isinstance(raw.columns, pd.MultiIndex):
                continue
            have = set(raw.columns.get_level_values(0))
            for t in part:
                if t not in have:
                    continue
                sub = raw[t]
                if "Close" not in sub.columns or sub["Close"].notna().sum() == 0:
                    continue
                ok.append(t)
                if "Dividends" in sub.columns:
                    dv = sub["Dividends"].fillna(0)
                    dv = dv[dv > 0]
                    for dt, a in dv.items():
                        d_t.append(t)
                        d_d.append(np.datetime64(pd.Timestamp(dt).date(), "D"))
                        d_a.append(float(a))
            time.sleep(1.0)
        if len(ok) == len(tickers):
            break
    return ok, d_t, d_d, d_a


def download_extra(path: str, log=print) -> None:
    from .data import load_universe

    stocks = load_universe()["ticker"].astype(str).tolist()
    ok, d_t, d_d, d_a = _dividends(stocks + [TOPIX_ETF] + SECTOR_ETFS, log)
    n_etf = sum(1 for t in d_t if t == TOPIX_ETF or t in SECTOR_ETFS)
    log(f"backtest_ideas: 配当 {len(ok)}/{len(stocks) + 1 + len(SECTOR_ETFS)} 銘柄、権利落ち {len(d_a)} 回"
        f"（うち ETF {n_etf} 回）")
    etf = _download_many(SECTOR_ETFS, "10y", 17, log)
    s_tickers = [t for t in SECTOR_ETFS if t in etf]
    s_dates, a = _stack(etf, s_tickers)
    np.savez_compressed(
        path, div_ok=np.array(ok), div_tickers=np.array(d_t),
        div_dates=np.array(d_d, dtype="datetime64[D]").astype("int64"), div_amounts=np.array(d_a, dtype=np.float64),
        s_dates=s_dates.astype("int64"), s_tickers=np.array(s_tickers), s_O=a["Open"], s_C=a["Close"],
    )
    log(f"backtest_ideas: 保存 {path}（業種 ETF {len(s_tickers)}）")


def load_extra(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    e = {k: z[k] for k in z.files}
    e["div_dates"] = e["div_dates"].astype("datetime64[D]")
    e["s_dates"] = e["s_dates"].astype("datetime64[D]")
    for k in ("div_ok", "div_tickers", "s_tickers"):
        e[k] = [str(x) for x in e[k]]
    return e


# ==========================================
# 当てはめる
# ==========================================

def buy_days(dates: np.ndarray) -> list[int]:
    i = int(np.searchsorted(dates, np.datetime64(FIRST_BUY)))
    out = []
    while i + HOLD - 1 < len(dates) and dates[i + HOLD - 1] <= np.datetime64(LAST_SELL):
        out.append(i)
        i += HOLD
    return out


def dividend_table(e: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    t = pd.Series(e["div_tickers"], dtype=object)
    if t.empty:
        return {}
    return {k: (e["div_dates"][np.asarray(ix)], e["div_amounts"][np.asarray(ix)]) for k, ix in t.groupby(t).groups.items()}


def paid(divs: dict, ticker: str, buy: np.datetime64, sell: np.datetime64) -> float:
    """buy の寄りで買い sell の引けまで持つと受け取る配当（権利落ち日が buy の翌日〜sell のもの）。"""
    if ticker not in divs:
        return 0.0
    d, a = divs[ticker]
    return float(a[(d > buy) & (d <= sell)].sum())


def dividend_yield(div_d: np.ndarray, div_a: np.ndarray, t: np.datetime64, close: float) -> float:
    """t までの1年（365日）に権利落ちした配当の合計 ÷ t の終値（%）。"""
    lo = t - np.timedelta64(365, "D")
    m = (div_d > lo) & (div_d <= t)
    return float(div_a[m].sum() / close * 100) if close > 0 else np.nan


def stock_rows(h: dict, e: dict, universe: pd.DataFrame, buys: list[int], divs: dict) -> pd.DataFrame:
    """選ぶ日ごとの、対象（L）の銘柄の値と、その回の成績（ret: 株価だけ、tr: 配当込み）。"""
    dates = h["dates"]
    col = {t: j for j, t in enumerate(h["tickers"])}
    tickers = [t for t in universe["ticker"] if t in col]
    order = {t: i for i, t in enumerate(tickers)}
    div_ok = set(e["div_ok"])
    none = (np.array([], dtype="datetime64[D]"), np.array([], dtype=np.float64))
    rows = []
    for t in tickers:
        j = col[t]
        ok = np.isfinite(h["C"][:, j]) & np.isfinite(h["O"][:, j])
        d = dates[ok]
        if len(d) < 60:
            continue
        o, c, v = h["O"][ok, j], h["C"][ok, j], h["V"][ok, j]
        f = factors(c, v)
        chg = np.sign(np.diff(c, prepend=np.nan))
        up25 = pd.Series(chg > 0).rolling(25, min_periods=1).sum().to_numpy()
        dn25 = pd.Series(chg < 0).rolling(25, min_periods=1).sum().to_numpy()
        div_d, div_a = divs.get(t, none)
        for bi in buys:
            D, t_sel = dates[bi], dates[bi - 1]
            k = int(np.searchsorted(d, t_sel, side="right")) - 1
            if k < 0 or d[k] != t_sel:
                continue
            start4 = (pd.Timestamp(D) - pd.DateOffset(months=4)).to_datetime64().astype("datetime64[D]")
            if k - int(np.searchsorted(d, start4)) + 1 < 60:
                continue
            if not (f.at[k, "turn20"] >= MIN_AVG_TURNOVER) or f.at[k, "jump"] > 0:
                continue
            s0 = k + 1
            if s0 + HOLD - 1 >= len(d) or d[s0] != D:
                continue
            divy = np.nan
            if t in div_ok and k >= 249:
                divy = dividend_yield(div_d, div_a, t_sel, c[k])
            s1 = s0 + HOLD - 1
            got = float(div_a[(div_d > D) & (div_d <= d[s1])].sum())
            rows.append({"buy": str(D), "ticker": t, "order": order[t], "ret": (c[s1] / o[s0] - 1) * 100,
                         "tr": ((c[s1] + got) / o[s0] - 1) * 100,
                         "turn20": f.at[k, "turn20"], "high52": f.at[k, "high52"], "mom": f.at[k, "mom"],
                         "lowvol": f.at[k, "lowvol"], "rev": f.at[k, "rev"], "divy": divy,
                         "up25": up25[k], "dn25": dn25[k]})
    return pd.DataFrame(rows)


def pick(g: pd.DataFrame, idea: str) -> pd.DataFrame:
    """その回の、選び方ごとの銘柄（g はその回の対象 L の全銘柄）。"""
    if idea == "L_all":
        return g
    if idea in REFS:
        base = g
        idea = "B_" + idea[2:]
    else:
        base = g.sort_values(["turn20", "order"], ascending=[False, True]).head(BIG_N)
    big = base
    if idea == "B_all":
        return big
    if idea == "B_high52":
        x = big.dropna(subset=["high52"]).sort_values(["high52", "turn20", "order"], ascending=[False, False, True])
    elif idea == "B_mom":
        x = big.dropna(subset=["mom"]).sort_values(["mom", "order"], ascending=[False, True])
    elif idea == "B_lowvol":
        x = big.dropna(subset=["lowvol"]).sort_values(["lowvol", "order"], ascending=[True, True])
    elif idea == "B_rev":
        x = big.dropna(subset=["rev"]).sort_values(["rev", "order"], ascending=[True, True])
    elif idea == "L_div":
        x = g.dropna(subset=["divy"]).sort_values(["divy", "order"], ascending=[False, True])
    elif idea == "B_div":
        x = big.dropna(subset=["divy"]).sort_values(["divy", "order"], ascending=[False, True])
    else:
        raise ValueError(idea)
    return x.head(TOP_N)


def run(h: dict, e: dict, universe: pd.DataFrame, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """戻り値: (回ごとの成績, 選んだ銘柄)。列 <idea> は株価だけ、<idea>_tr は配当込み。"""
    dates = h["dates"]
    buys = buy_days(dates)
    log(f"backtest_ideas: {len(buys)} 回（{dates[buys[0]]}〜{dates[buys[-1] + HOLD - 1]}）")
    divs = dividend_table(e)
    rows = stock_rows(h, e, universe, buys, divs)
    log(f"backtest_ideas: 対象の行 {len(rows)}")
    col = {t: j for j, t in enumerate(h["tickers"])}
    tx = col[TOPIX_ETF]
    topix_c = pd.Series(h["C"][:, tx], index=pd.DatetimeIndex(dates))
    ma200 = topix_c.dropna().rolling(200).mean().reindex(topix_c.index)
    reg = regimes(h, np.array([dates[bi] for bi in buys])).set_index("date")["regime"]

    # 業種 ETF（日付は ETF の足）
    s_dates, s_tickers = e["s_dates"], e["s_tickers"]
    s_close = pd.DataFrame(e["s_C"], index=pd.DatetimeIndex(s_dates), columns=s_tickers)
    s_open = pd.DataFrame(e["s_O"], index=pd.DatetimeIndex(s_dates), columns=s_tickers)

    months, chosen = [], []
    state = {k: None for k in TIMING_IDEAS}
    for bi in buys:
        D, t_sel, sell = dates[bi], dates[bi - 1], dates[bi + HOLD - 1]
        g = rows[rows["buy"] == str(D)]
        o_t, c_t = h["O"][bi, tx], h["C"][bi + HOLD - 1, tx]
        topix = (c_t / o_t - 1) * 100
        topix_tr = ((c_t + paid(divs, TOPIX_ETF, D, sell)) / o_t - 1) * 100
        rec = {"buy": str(D), "sell": str(sell), "topix": topix, "topix_tr": topix_tr, "n_L": len(g)}
        for idea in STOCK_IDEAS + REFS:
            p = pick(g, idea)
            ok = len(p) >= TOP_N
            rec[idea] = p["ret"].mean() - COST if ok else np.nan
            rec[f"{idea}_tr"] = p["tr"].mean() - COST if ok else np.nan
            if idea not in ("B_all", "L_all"):
                for rank, r in enumerate(p.itertuples(), 1):
                    chosen.append({"buy": str(D), "idea": idea, "rank": rank, "ticker": r.ticker, "ret": r.ret,
                                   "tr": r.tr})
        # 業種の乗り換え
        ts, tD, tE = pd.Timestamp(t_sel), pd.Timestamp(D), pd.Timestamp(sell)
        for idea, (n, ascending) in SECTOR_IDEAS.items():
            vals = []
            for k, etf in enumerate(s_tickers):
                cs = s_close[etf].dropna()
                if ts not in cs.index or tD not in s_open.index or tE not in cs.index:
                    continue
                pos = cs.index.get_loc(ts)
                o = s_open.at[tD, etf]
                if pos < n or not np.isfinite(o):
                    continue
                past = cs.iloc[pos] / cs.iloc[pos - n] - 1
                ret = (cs.at[tE] / o - 1) * 100
                tr = ((cs.at[tE] + paid(divs, etf, D, sell)) / o - 1) * 100
                vals.append((past, k, etf, ret, tr))
            vals.sort(key=lambda x: (x[0] if ascending else -x[0], x[1]))
            top = vals[:SECTOR_N]
            ok = len(top) == SECTOR_N
            rec[idea] = np.mean([x[3] for x in top]) - COST if ok else np.nan
            rec[f"{idea}_tr"] = np.mean([x[4] for x in top]) - COST if ok else np.nan
            for rank, x in enumerate(top, 1):
                chosen.append({"buy": str(D), "idea": idea, "rank": rank, "ticker": x[2], "ret": x[3], "tr": x[4]})
        # 買う時期（TOPIX を持つか休むか）
        ad = g["up25"].sum() / g["dn25"].sum() * 100 if g["dn25"].sum() > 0 else np.nan
        regime = reg.get(D, "neutral")
        on = {
            "T_ma200": bool(np.isfinite(ma200.get(ts, np.nan)) and topix_c.get(ts, np.nan) > ma200.get(ts, np.nan)),
            "T_on": regime == "risk_on",
            "T_not_off": regime != "risk_off",
            "T_ad": bool(np.isfinite(ad) and ad <= 120),
        }
        for idea in TIMING_IDEAS:
            cost = SWITCH_COST if state[idea] is not None and state[idea] != on[idea] else 0.0
            state[idea] = on[idea]
            rec[idea] = (topix if on[idea] else 0.0) - cost
            rec[f"{idea}_tr"] = (topix_tr if on[idea] else 0.0) - cost
            rec[f"{idea}_in"] = on[idea]
        rec["regime"], rec["ad25"] = regime, ad
        months.append(rec)
    return pd.DataFrame(months), pd.DataFrame(chosen)


def summarize(m: pd.DataFrame, total: bool = False) -> pd.DataFrame:
    """total=False は株価だけ（決めておいた数え方）、True は配当込み（TOPIX も配当込み）。"""
    sfx = "_tr" if total else ""
    bench = "topix" + sfx
    out = []
    for idea in IDEAS + REFS:
        x = m[[idea + sfx, bench, "buy"]].dropna()
        diff = x[idea + sfx] - x[bench]
        yr = diff.groupby(x["buy"].str[:4]).sum()
        first = diff[x["buy"] < "2022-01-01"].sum()
        second = diff[x["buy"] >= "2022-01-01"].sum()
        eq = np.cumprod(1 + x[idea + sfx].to_numpy() / 100)
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 and diff.std(ddof=1) > 0 else np.nan
        row = {
            "idea": idea, "months": len(x), "mean": x[idea + sfx].mean(), "excess": diff.mean(), "t": t,
            "beat_years": int((yr > 0).sum()), "first_half": first, "second_half": second,
            "total": (eq[-1] - 1) * 100 if len(eq) else np.nan,
            "max_dd": float((eq / np.maximum.accumulate(eq) - 1).min() * 100) if len(eq) else np.nan,
        }
        if f"{idea}_in" in m.columns:
            row["in_share"] = m[f"{idea}_in"].mean() * 100
        row["pass"] = (bool(row["excess"] > 0 and t >= T_MIN and row["beat_years"] >= 5 and first > 0 and second > 0)
                       if idea in IDEAS else np.nan)
        out.append(row)
    tp = np.cumprod(1 + m[bench].to_numpy() / 100)
    out.append({"idea": "TOPIX", "months": len(m), "mean": m[bench].mean(), "total": (tp[-1] - 1) * 100,
                "max_dd": float((tp / np.maximum.accumulate(tp) - 1).min() * 100)})
    return pd.DataFrame(out)


def main(argv: list[str]) -> int:
    if argv and argv[0] == "extra" and len(argv) == 2:
        download_extra(argv[1])
        return 0
    if argv and argv[0] == "run" and len(argv) == 4:
        from .data import load_universe

        h, e = load(argv[1]), load_extra(argv[2])
        out = Path(argv[3])
        out.mkdir(parents=True, exist_ok=True)
        months, chosen = run(h, e, load_universe())
        months.to_csv(out / "ideas_months.csv", index=False)
        chosen.to_csv(out / "ideas_picks.csv.gz", index=False)
        pd.set_option("display.width", 200)
        for total, name in ((False, "ideas_summary.csv"), (True, "ideas_summary_tr.csv")):
            s = summarize(months, total)
            s.to_csv(out / name, index=False)
            print("配当込み" if total else "株価だけ（決めておいた数え方）")
            print(s.round(2).to_string(index=False))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

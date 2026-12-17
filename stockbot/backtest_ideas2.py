"""確かめの3回目。ルールは docs/ideas2_plan_2026-12-17.md（結果を見る前に決めたもの）。

A. 地合いスコアの向き（2006〜2017）  B. 200日線の向き（2006〜2017）  C. 出来高を伴う急騰の後追い（と急落の後）
D. 月末月初（2006〜2025）  E. 配当の権利取りの前（3月・9月）

GitHub Actions の中で動かす（.github/workflows/backtest_ideas2.yml）:
    python -m stockbot.backtest_ideas2 long LONG.npz                        … 1306.T と米国の長い日足、1306.T の分配金
    python -m stockbot.backtest_ideas2 run HIST.npz EXTRA.npz LONG.npz OUTDIR

成績は配当込み（持っている間に権利落ちした配当を売る日に足す。TOPIX は 1306.T の分配金）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import TOPIX_ETF, US_TICKERS, _download_many, _stack, load, regimes
from .backtest_factors import COST, factors
from .backtest_ideas import _dividends, dividend_table, dividend_yield, load_extra, paid
from .clock import holidays
from .screen import MIN_AVG_TURNOVER

OLD = ("2006-01-01", "2017-12-31")       # A・B の確かめの期間（前回の期間を含めない）
NEW = ("2018-01-01", "2025-12-30")       # 前回と同じ期間（C・E と、A・B の参考）
D_SPAN = ("2006-01-01", "2025-12-31")
D_HALF = "2016-01-01"
MOVE, MOVE_MAX, VOL_X, GAP = 0.07, 0.5, 3.0, 20
HOLDS = (20, 60)
NW_LAG = {20: 1, 60: 3}
LAST_N, FIRST_N = 4, 3                   # 月末の4営業日と月初の3営業日
ETF_COST = 0.1
E_MONTHS = (3, 9)
E_YIELD = 3.0
T_NEW, T_CONFIRM = 3.0, 2.0


# ==========================================
# 長い日足（Actions の中で）
# ==========================================

def download_long(path: str, log=print) -> None:
    jp = _download_many([TOPIX_ETF], "max", 1, log)
    us = _download_many(US_TICKERS, "max", 10, log)
    dates, a = _stack(jp, [TOPIX_ETF])
    us_dates, u = _stack(us, US_TICKERS)
    _, d_t, d_d, d_a = _dividends([TOPIX_ETF], log, period="max")
    np.savez_compressed(
        path, dates=dates.astype("int64"), tickers=np.array([TOPIX_ETF]),
        O=a["Open"], H=a["High"], L=a["Low"], C=a["Close"], V=a["Volume"],
        us_dates=us_dates.astype("int64"), us_tickers=np.array(US_TICKERS), us_close=u["Close"],
        div_dates=np.array(d_d, dtype="datetime64[D]").astype("int64"), div_amounts=np.array(d_a, dtype=np.float64),
    )
    log(f"backtest_ideas2: 保存 {path}（1306.T {dates[0]}〜{dates[-1]}・{len(dates)} 日、米国 {us_dates[0]}〜、"
        f"分配金 {len(d_a)} 回）")


def load_long(path: str) -> dict:
    h = load(path)
    h["div_dates"] = h["div_dates"].astype("datetime64[D]")
    return h


# ==========================================
# 数え方
# ==========================================

def _mean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.mean()) if len(x) else np.nan


def welch(a, b) -> tuple[float, float]:
    """2つの組の平均の差と t 値（Welch）。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d / se if se > 0 else np.nan


def nw_t(x, lag: int) -> float:
    """平均の t 値（Newey–West。lag=0 ならふつうの t 値と同じ分散の式で、自由度の補正はしない）。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    u = x - x.mean()
    s = u @ u / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    se = np.sqrt(s / n)
    return x.mean() / se if se > 0 else np.nan


def blocks(dates: np.ndarray, span: tuple[str, str], n: int) -> list[int]:
    """span の最初の営業日から n 営業日ごと（重ならない）。最後の回の終わりが span の中に収まるところまで。"""
    i = int(np.searchsorted(dates, np.datetime64(span[0])))
    out = []
    while i + n - 1 < len(dates) and dates[i + n - 1] <= np.datetime64(span[1]):
        out.append(i)
        i += n
    return out


def _holiday_array() -> np.ndarray:
    return np.array(sorted(holidays()), dtype="datetime64[D]")


def drop_holidays(h: dict) -> dict:
    """yfinance の日足に入っている東証の休業日の行を外す（2017-07〜2018-12 に、値が動かない行が20日ほどある）。
    休業日の表は 2015 年から（それより前は出来高0の行を外す: topix_series）。"""
    keep = ~np.isin(h["dates"], _holiday_array())
    if keep.all():
        return h
    out = dict(h)
    out["dates"] = h["dates"][keep]
    for k in ("O", "H", "L", "C", "V"):
        if k in h:
            out[k] = h[k][keep]
    return out


def adjust_splits(d: np.ndarray, o: np.ndarray, c: np.ndarray, div_d: np.ndarray, div_a: np.ndarray,
                  log=print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1日で半分以下・1.5倍以上になったところを、反映されていない分割・併合とみなし、その前の値と配当を割り戻す
    （1306.T は 2014 年末に1口→10口。yfinance の日足はそこで約90%下がっている）。"""
    o, c, div_a = o.astype(float).copy(), c.astype(float).copy(), div_a.astype(float).copy()
    for i in np.flatnonzero((c[1:] / c[:-1] < 0.5) | (c[1:] / c[:-1] > 1.5)) + 1:
        ratio = c[i - 1] / c[i]
        k = float(round(ratio)) if ratio >= 1 else 1 / round(1 / ratio)
        if k == 1 or abs(ratio / k - 1) > 0.15:
            log(f"backtest_ideas2: {d[i]} の動き（{(1 / ratio - 1) * 100:+.0f}%）は分割とみなせないので、そのまま")
            continue
        o[:i] /= k
        c[:i] /= k
        div_a[div_d < d[i]] /= k
        log(f"backtest_ideas2: {d[i]} を分割（1→{k:g}）とみなして、その前の値を割り戻した")
    return o, c, div_a


def topix_series(L: dict, log=print) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """1306.T の日足（値と出来高がある日。東証の休業日を外し、反映されていない分割を直す）と分配金。"""
    j = L["tickers"].index(TOPIX_ETF)
    ok = np.isfinite(L["O"][:, j]) & np.isfinite(L["C"][:, j]) & (np.nan_to_num(L["V"][:, j]) > 0)
    ok &= ~np.isin(L["dates"], _holiday_array())
    d = L["dates"][ok]
    o, c, div_a = adjust_splits(d, L["O"][ok, j], L["C"][ok, j], L["div_dates"], L["div_amounts"], log)
    return d, o, c, {TOPIX_ETF: (L["div_dates"], div_a)}


def total(o: np.ndarray, c: np.ndarray, d: np.ndarray, divs: dict, ticker: str, i: int, k: int) -> float:
    """i の寄りで買い k の引けで売る（配当込み、%）。"""
    return ((c[k] + paid(divs, ticker, d[i], d[k])) / o[i] - 1) * 100


def verdict(diff: float, t: float, bar: float) -> str:
    if np.isfinite(t) and diff < 0 and t <= -bar:
        return "逆向き"
    if np.isfinite(t) and diff > 0 and t >= bar:
        return "順向き"
    return "向きなし"


# ==========================================
# A. 地合いスコアの向き
# ==========================================

def part_a(L: dict, log=print) -> tuple[list[dict], pd.DataFrame]:
    d, o, c, divs = topix_series(L, log)
    summary, rows = [], []
    for period, span in (("2006-2017", OLD), ("2018-2025", NEW)):
        for n in (1, 5, 20):
            idx = blocks(d, span, n)
            if not idx:
                continue
            reg = regimes(L, d[idx])
            r = np.array([total(o, c, d, divs, TOPIX_ETF, i, i + n - 1) for i in idx])
            on = (reg["regime"] == "risk_on").to_numpy()
            off = (reg["regime"] == "risk_off").to_numpy()
            diff, t = welch(r[on], r[~on])
            diff_off, t_off = welch(r[off], r[~off])
            summary.append({
                "test": f"A{n}", "period": period, "start": str(d[idx[0]]), "end": str(d[idx[-1] + n - 1]), "n": len(r), "n_a": int(on.sum()), "a": _mean(r[on]),
                "b": _mean(r[~on]), "diff": diff, "t": t, "n_off": int(off.sum()), "off": _mean(r[off]),
                "diff_off": diff_off, "t_off": t_off,
                "verdict": verdict(diff, t, T_CONFIRM) if (n == 20 and period == "2006-2017") else "",
            })
            for k, i in enumerate(idx):
                rows.append({"test": f"A{n}", "date": str(d[i]), "score": int(reg["score"].iloc[k]),
                             "regime": reg["regime"].iloc[k], "ret": r[k]})
    return summary, pd.DataFrame(rows)


# ==========================================
# B. 200日線の向き
# ==========================================

def part_b(L: dict, log=print) -> tuple[list[dict], pd.DataFrame]:
    d, o, c, divs = topix_series(L, log)
    ma = pd.Series(c).rolling(200).mean().to_numpy()
    summary, rows = [], []
    for period, span in (("2006-2017", OLD), ("2018-2025", NEW)):
        idx = [i for i in blocks(d, span, 20) if i >= 200]
        above = np.array([c[i - 1] > ma[i - 1] for i in idx])
        r = np.array([total(o, c, d, divs, TOPIX_ETF, i, i + 19) for i in idx])
        diff, t = welch(r[above], r[~above])
        summary.append({"test": "B20", "period": period, "start": str(d[idx[0]]), "end": str(d[idx[-1] + 19]),
                        "n": len(r), "n_a": int(above.sum()), "a": _mean(r[above]),
                        "b": _mean(r[~above]), "diff": diff, "t": t,
                        "verdict": verdict(diff, t, T_CONFIRM) if period == "2006-2017" else ""})
        rows += [{"test": "B20", "date": str(d[i]), "above": bool(a), "ret": x} for i, a, x in zip(idx, above, r)]
    return summary, pd.DataFrame(rows)


# ==========================================
# C. 出来高を伴う急騰の後追い（と急落の後）
# ==========================================

def liquid_before(f: pd.DataFrame, d: np.ndarray, k: int, start: np.datetime64) -> bool:
    """k の日の時点で対象（L）に入っているか: k の売買代金・k までの飛び・start から k までの足の数。"""
    if k < 0 or not (f.at[k, "turn20"] >= MIN_AVG_TURNOVER) or f.at[k, "jump"] > 0:
        return False
    return k - int(np.searchsorted(d, start)) + 1 >= 60


def months_before(day: np.datetime64, n: int = 4) -> np.datetime64:
    return (pd.Timestamp(day) - pd.DateOffset(months=n)).to_datetime64().astype("datetime64[D]")


def part_c(h: dict, e: dict, universe: pd.DataFrame, log=print) -> pd.DataFrame:
    dates = h["dates"]
    col = {t: j for j, t in enumerate(h["tickers"])}
    divs = dividend_table(e)
    tx = col[TOPIX_ETF]
    t_ok = np.isfinite(h["O"][:, tx]) & np.isfinite(h["C"][:, tx])
    td, to, tc = dates[t_ok], h["O"][t_ok, tx], h["C"][t_ok, tx]
    lo, hi = np.datetime64(NEW[0]), np.datetime64(NEW[1])
    rows = []
    for t in [x for x in universe["ticker"] if x in col]:
        j = col[t]
        ok = np.isfinite(h["C"][:, j]) & np.isfinite(h["O"][:, j])
        d = dates[ok]
        if len(d) < 80:
            continue
        o, c, v = h["O"][ok, j], h["C"][ok, j], h["V"][ok, j]
        f = factors(c, v)
        r = np.r_[np.nan, c[1:] / c[:-1] - 1]
        vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
        with np.errstate(invalid="ignore"):
            big = (np.abs(r) >= MOVE) & (np.abs(r) <= MOVE_MAX) & (vavg > 0) & (v >= VOL_X * vavg)
        last = {"up": -10 ** 9, "down": -10 ** 9}
        for k in np.flatnonzero(big):
            kind = "up" if r[k] > 0 else "down"
            if k - last[kind] <= GAP:
                last[kind] = k
                continue
            last[kind] = k
            b = k + 1
            if b >= len(d) or d[b] < lo or not liquid_before(f, d, k - 1, months_before(d[k])):
                continue
            for n in HOLDS:
                s = b + n - 1
                if s >= len(d) or d[s] > hi:
                    continue
                ib, is_ = np.searchsorted(td, d[b]), np.searchsorted(td, d[s])
                if is_ >= len(td) or td[ib] != d[b] or td[is_] != d[s]:
                    continue
                ret = total(o, c, d, divs, t, b, s)
                tp = total(to, tc, td, divs, TOPIX_ETF, ib, is_)
                rows.append({"kind": kind, "hold": n, "ticker": t, "event": str(d[k]), "buy": str(d[b]),
                             "sell": str(d[s]), "move": r[k] * 100, "vol_x": v[k] / vavg[k], "ret": ret, "topix": tp,
                             "excess": ret - COST - tp})
    out = pd.DataFrame(rows)
    log(f"backtest_ideas2: C の出来事 {len(out)} 行")
    return out


def event_stats(ev: pd.DataFrame, key: str, lag: int | None) -> dict:
    """出来事の差を key（月など）ごとに平均し、その平均・t 値・年ごと・前半後半。"""
    if ev.empty:
        return {"n": 0}
    m = ev.groupby(key)["excess"].mean().sort_index()
    yr = m.groupby(m.index.str[:4]).sum()
    first, second = m[m.index < "2022"].sum(), m[m.index >= "2022"].sum()
    t = nw_t(m.to_numpy(), lag) if lag else (m.mean() / (m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else np.nan)
    ok = bool(m.mean() > 0 and t >= T_NEW and (yr > 0).sum() >= 5 and first > 0 and second > 0)
    return {"n": len(ev), "groups": len(m), "a": ev["ret"].mean(), "b": ev["topix"].mean(), "diff": m.mean(), "t": t,
            "win": (ev["excess"] > 0).mean() * 100, "beat_years": int((yr > 0).sum()), "first_half": first,
            "second_half": second, "pass": ok}


def summarize_c(ev: pd.DataFrame) -> list[dict]:
    out = []
    for kind in ("up", "down"):
        for n in HOLDS:
            x = ev[(ev["kind"] == kind) & (ev["hold"] == n)] if not ev.empty else ev
            x = x.assign(month=x["buy"].str[:7]) if not x.empty else x
            s = event_stats(x, "month", NW_LAG[n])
            if kind == "down":
                s["pass"] = np.nan                    # 参考（判定しない）
            out.append({"test": f"C{n}_{kind}", "period": "2018-2025", **s})
    return out


# ==========================================
# D. 月末月初
# ==========================================

def tom_flags(d: np.ndarray) -> np.ndarray:
    """月の最後の LAST_N 営業日と、最初の FIRST_N 営業日を True にする。"""
    m = d.astype("datetime64[M]")
    flag = np.zeros(len(d), dtype=bool)
    starts = np.r_[0, np.flatnonzero(m[1:] != m[:-1]) + 1]
    ends = np.r_[starts[1:], len(d)]
    for s, e in zip(starts, ends):
        flag[s:min(e, s + FIRST_N)] = True
        flag[max(s, e - LAST_N):e] = True
    return flag


def part_d(L: dict, log=print) -> tuple[list[dict], pd.DataFrame]:
    d, o, c, divs = topix_series(L, log)
    r = np.full(len(d), np.nan)
    for i in range(1, len(d)):
        r[i] = ((c[i] + paid(divs, TOPIX_ETF, d[i - 1], d[i])) / c[i - 1] - 1) * 100
    flag = tom_flags(d)
    span = (d >= np.datetime64(D_SPAN[0])) & (d <= np.datetime64(D_SPAN[1])) & np.isfinite(r)
    first = d < np.datetime64(D_HALF)
    diff, t = welch(r[span & flag], r[span & ~flag])
    d1, t1 = welch(r[span & flag & first], r[span & ~flag & first])
    d2, t2 = welch(r[span & flag & ~first], r[span & ~flag & ~first])
    # 7日だけ持つ: 月末の4営業日の前の日の引けで買い、月初の3営業日目の引けで売る（1回ごとに往復 ETF_COST）
    win, i = [], 1
    idx = np.flatnonzero(span)
    while i < len(idx):
        k = idx[i]
        if flag[k] and not flag[idx[i - 1]]:
            j = i
            while j < len(idx) and flag[idx[j]]:
                j += 1
            seg = r[idx[i:j]]
            win.append({"start": str(d[idx[i]]), "end": str(d[idx[j - 1]]), "days": len(seg),
                        "ret": (np.prod(1 + seg / 100) - 1) * 100 - ETF_COST})
            i = j
        else:
            i += 1
    w = pd.DataFrame(win)
    hold = (np.prod(1 + r[span] / 100) - 1) * 100
    strat = (np.prod(1 + w["ret"].to_numpy() / 100) - 1) * 100 if len(w) else np.nan
    ok = bool(diff > 0 and t >= T_NEW and d1 > 0 and d2 > 0)
    used = d[span]
    summary = [{"test": "D", "period": "2006-2025", "start": str(used[0]), "end": str(used[-1]),
                "n": int((span & flag).sum()), "n_b": int((span & ~flag).sum()),
                "a": _mean(r[span & flag]), "b": _mean(r[span & ~flag]), "diff": diff, "t": t,
                "first_half": d1, "first_t": t1, "second_half": d2, "second_t": t2, "pass": ok,
                "windows": len(w), "strategy_total": strat, "hold_total": hold}]
    return summary, w


# ==========================================
# E. 配当の権利取りの前
# ==========================================

def part_e(h: dict, e: dict, universe: pd.DataFrame, log=print) -> pd.DataFrame:
    dates = h["dates"]
    col = {t: j for j, t in enumerate(h["tickers"])}
    divs = dividend_table(e)
    tx = col[TOPIX_ETF]
    t_ok = np.isfinite(h["O"][:, tx]) & np.isfinite(h["C"][:, tx])
    td, to, tc = dates[t_ok], h["O"][t_ok, tx], h["C"][t_ok, tx]
    lo, hi = np.datetime64(NEW[0]), np.datetime64(NEW[1])
    rows = []
    for t in [x for x in universe["ticker"] if x in col and x in divs]:
        j = col[t]
        ok = np.isfinite(h["C"][:, j]) & np.isfinite(h["O"][:, j])
        d = dates[ok]
        if len(d) < 80:
            continue
        o, c, v = h["O"][ok, j], h["C"][ok, j], h["V"][ok, j]
        f = factors(c, v)
        dd, da = divs[t]
        for X in np.unique(dd):
            if pd.Timestamp(X).month not in E_MONTHS or X < lo or X > hi:
                continue
            kx = int(np.searchsorted(d, X))
            if kx >= len(d) or d[kx] - X > np.timedelta64(5, "D"):
                continue
            sel, b = kx - 21, kx - 20
            if sel < 0 or d[b] < lo or not liquid_before(f, d, sel, months_before(d[b])):
                continue
            y = dividend_yield(dd, da, d[sel], c[sel])
            if not (y >= E_YIELD):
                continue
            for kind, s in (("pre", kx - 1), ("through", kx + 19)):
                if s >= len(d) or d[s] > hi:
                    continue
                ib, is_ = np.searchsorted(td, d[b]), np.searchsorted(td, d[s])
                if is_ >= len(td) or td[ib] != d[b] or td[is_] != d[s]:
                    continue
                ret = total(o, c, d, divs, t, b, s)
                tp = total(to, tc, td, divs, TOPIX_ETF, ib, is_)
                rows.append({"kind": kind, "ticker": t, "ex": str(X), "buy": str(d[b]), "sell": str(d[s]),
                             "yield": y, "ret": ret, "topix": tp, "excess": ret - COST - tp})
    out = pd.DataFrame(rows)
    log(f"backtest_ideas2: E の出来事 {len(out)} 行")
    return out


def summarize_e(ev: pd.DataFrame) -> list[dict]:
    out = []
    for kind in ("pre", "through"):
        x = ev[ev["kind"] == kind] if not ev.empty else ev
        x = x.assign(exm=x["ex"].str[:7]) if not x.empty else x
        s = event_stats(x, "exm", None)
        if kind == "through":
            s["pass"] = np.nan
        out.append({"test": f"E_{kind}", "period": "2018-2025", **s})
    return out


# ==========================================

def main(argv: list[str]) -> int:
    if argv and argv[0] == "long" and len(argv) == 2:
        download_long(argv[1])
        return 0
    if argv and argv[0] == "run" and len(argv) == 5:
        from .data import load_universe

        h, e, L = drop_holidays(load(argv[1])), load_extra(argv[2]), load_long(argv[3])
        out = Path(argv[4])
        out.mkdir(parents=True, exist_ok=True)
        uni = load_universe()
        sa, ra = part_a(L)
        sb, rb = part_b(L, log=lambda m: None)
        sd, wd = part_d(L, log=lambda m: None)
        evc = part_c(h, e, uni)
        eve = part_e(h, e, uni)
        summary = pd.DataFrame(sa + sb + summarize_c(evc) + sd + summarize_e(eve))
        summary.to_csv(out / "ideas2_summary.csv", index=False)
        pd.concat([ra, rb]).to_csv(out / "ideas2_timing.csv", index=False)
        wd.to_csv(out / "ideas2_tom.csv", index=False)
        evc.to_csv(out / "ideas2_c_events.csv.gz", index=False)
        eve.to_csv(out / "ideas2_e_events.csv.gz", index=False)
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 40)
        print(summary.round(3).to_string(index=False))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

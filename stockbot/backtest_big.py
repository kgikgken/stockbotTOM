"""割安で強い大型株（配当利回りの上位10 ＋ 52週高値に近い上位10）を、まだ使っていない 2009〜2017 年で確かめる。
ルールは docs/verify_plan_2027-01-01.md（結果を見る前に決めたもの）。

GitHub Actions の中で動かす（.github/workflows/verify_two.yml）:
    python -m stockbot.backtest_big download old OLD.npz   … 2007-06〜2018-02 の日足と配当（今の銘柄リスト）
    python -m stockbot.backtest_big download new NEW.npz   … 2016-10〜2026-01 の日足と配当（同じ）
    python -m stockbot.backtest_big run OLD.npz NEW.npz LONG.npz OUTDIR

選び方・売買・手数料・配当の数え方は stockbot/backtest_ideas.py（2018〜2025 の確かめ）と同じ関数を使う。
2018〜2025 も同じコードで数え直して、前の結果（ideas_months.csv）と合うかを確かめる。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import FIELDS, TOPIX_ETF, _stack, load
from .backtest_factors import COST, HOLD
from .backtest_ideas import TOP_N, dividend_table, paid, pick, stock_rows
from .backtest_ideas2 import load_long, topix_series

FETCH = {"old": ("2007-06-01", "2018-02-10"), "new": ("2016-10-01", "2026-01-31")}   # 2026-02〜07 は取らない
OLD = ("2009-01-05", "2017-12-29")       # 最初に買う日はこの日以降、最後の売る日はこの日まで（今回の判定）
NEW = ("2018-01-05", "2025-12-30")       # 前に見た期間（合わせて数えるのに使う）
SPLIT = "2014"                           # 2009〜2013 を前半、2014〜2017 を後半
BASKETS = ("B_div", "B_high52", "B_mom", "B_all", "L_all")
MIX = ("B_div", "B_high52")
PER_YEAR = 245 / HOLD
MAX_DIV = 0.5                            # 1回の配当がこれ（株価に対する割合）を超えたらデータの誤りとみなす
INDEX_YIELD = 0.019                      # 1306.T の分配金が無い年（2009〜2012）に仮定する利回り（2013〜2019 の平均あたり）
T_ALL, EDGE_MIN, YEARS_MIN = 2.0, 2.0, 5


def download(which: str, path: str, log=print) -> None:
    import yfinance as yf

    from .data import _one, load_universe

    tickers = load_universe()["ticker"].astype(str).tolist()
    frames, d_t, d_d, d_a = {}, [], [], []
    for size in (100, 20):
        missing = [t for t in tickers if t not in frames]
        for i in range(0, len(missing), size):
            part = missing[i:i + size]
            try:
                raw = yf.download(part, start=FETCH[which][0], end=FETCH[which][1], interval="1d", auto_adjust=False,
                                  actions=True, progress=False, group_by="ticker", threads=4)
            except Exception as e:
                log(f"backtest_big: 取得に失敗（{len(part)}銘柄）: {e!r}"[:200])
                continue
            if raw is None or raw.empty:
                continue
            for t in part:
                df = _one(raw, t)
                if df is None:
                    continue
                frames[t] = df.droplevel(1, axis=1)[list(FIELDS)]
                if "Dividends" in raw[t].columns:
                    dv = raw[t]["Dividends"].fillna(0)
                    for dt, a in dv[dv > 0].items():
                        d_t.append(t)
                        d_d.append(np.datetime64(pd.Timestamp(dt).date(), "D"))
                        d_a.append(float(a))
            time.sleep(1.0)
    got = [t for t in tickers if t in frames]
    dates, a = _stack(frames, got)
    np.savez_compressed(
        path, dates=dates.astype("int64"), tickers=np.array(got),
        O=a["Open"], H=a["High"], L=a["Low"], C=a["Close"], V=a["Volume"],
        us_dates=np.array([], dtype="int64"), us_tickers=np.array([], dtype="<U1"), us_close=np.zeros((0, 0)),
        div_ok=np.array(got), div_tickers=np.array(d_t),
        div_dates=np.array(d_d, dtype="datetime64[D]").astype("int64"), div_amounts=np.array(d_a, dtype=np.float64),
    )
    log(f"backtest_big: 保存 {path}（{len(dates)} 日 × {len(got)}/{len(tickers)} 銘柄、配当 {len(d_a)} 回）")


def index_series(path: str, log=print) -> tuple:
    """比べる相手（1306.T）の日足と分配金。yfinance の分配金は、2015 年の分が10倍で、2009〜2012 年の分が無いので直す。"""
    td, to, tc, tdiv = topix_series(load_long(path), log=lambda m: None)
    dd, da = (np.array(x) for x in tdiv[TOPIX_ETF])
    da = da.astype(float)
    price = tc[np.clip(np.searchsorted(td, dd) - 1, 0, len(td) - 1)]
    big = da > 0.05 * price
    if big.any():
        log(f"backtest_big: 1306.T の分配金を10分の1に直した: {[str(x) for x in dd[big]]}")
        da = np.where(big, da / 10, da)
    have = {str(x)[:4] for x in dd}
    for y in range(int(str(td[0])[:4]), 2018):
        if str(y) not in have:
            i = int(np.searchsorted(td, np.datetime64(f"{y}-07-10")))
            dd, da = np.append(dd, td[i]), np.append(da, tc[i - 1] * INDEX_YIELD)
            log(f"backtest_big: 1306.T の {y} 年の分配金が無いので、{INDEX_YIELD:.1%} と仮定して {td[i]} に足した")
    k = np.argsort(dd)
    return td, to, tc, {TOPIX_ETF: (dd[k], da[k])}


def load_prices(path: str, log=print) -> tuple[dict, dict]:
    """日足と配当。1回の配当が株価の半分を超えるもの（単位の誤り）は外す。"""
    h = load(path)
    e = {"div_ok": [str(x) for x in h["div_ok"]], "div_tickers": [str(x) for x in h["div_tickers"]],
         "div_dates": h["div_dates"].astype("datetime64[D]"), "div_amounts": h["div_amounts"].astype(float)}
    col = {t: j for j, t in enumerate(h["tickers"])}
    close = pd.DataFrame(h["C"]).ffill().to_numpy()
    k = np.searchsorted(h["dates"], e["div_dates"], side="right") - 1
    price = np.array([close[i, col[t]] if t in col and i >= 0 else np.nan for i, t in zip(k, e["div_tickers"])], dtype=float)
    with np.errstate(invalid="ignore"):
        bad = e["div_amounts"] > MAX_DIV * price
    if bad.any():
        names = sorted({t for t, x in zip(e["div_tickers"], bad) if x})
        log(f"backtest_big: 株価の{MAX_DIV:.0%}を超える配当 {int(bad.sum())} 回を外した: {' '.join(names[:20])}")
        e["div_tickers"] = [t for t, x in zip(e["div_tickers"], bad) if not x]
        e["div_dates"], e["div_amounts"] = e["div_dates"][~bad], e["div_amounts"][~bad]
    return h, e


def on_calendar(h: dict, cal: np.ndarray) -> dict:
    """東証の休業日の行を外す: TOPIX（1306.T）に足がある日だけにする。1306.T の足が始まる 2009-01 より前（52週高値と
    配当利回りの計算にだけ使う）は、3割以上の銘柄に出来高がある日だけにする。"""
    traded = (np.nan_to_num(h["V"]) > 0).sum(axis=1) >= 0.3 * np.maximum(np.isfinite(h["C"]).sum(axis=1), 1)
    keep = np.isin(h["dates"], cal) | ((h["dates"] < cal[0]) & traded)
    out = dict(h)
    out["dates"] = h["dates"][keep]
    for k in ("O", "H", "L", "C", "V"):
        out[k] = h[k][keep]
    return out


def buy_index(dates: np.ndarray, span: tuple[str, str]) -> list[int]:
    i = int(np.searchsorted(dates, np.datetime64(span[0])))
    out = []
    while i + HOLD - 1 < len(dates) and dates[i + HOLD - 1] <= np.datetime64(span[1]):
        out.append(i)
        i += HOLD
    return out


def months(h: dict, e: dict, topix: tuple, universe: pd.DataFrame, span: tuple[str, str], log=print
           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1回（20営業日）ごとの成績（手数料後・配当込み、%）と、選んだ銘柄。"""
    td, to, tc, tdiv = topix
    buys = [b for b in buy_index(h["dates"], span) if b > 0]
    rows = stock_rows(h, e, universe, buys, dividend_table(e))
    log(f"backtest_big: {span[0][:4]}〜{span[1][:4]} {len(buys)} 回・対象の行 {len(rows)}")
    by = dict(tuple(rows.groupby("buy")))
    out, chosen = [], []
    for bi in buys:
        D, S = h["dates"][bi], h["dates"][bi + HOLD - 1]
        g = by.get(str(D))
        if g is None:
            continue
        i, k = int(np.searchsorted(td, D)), int(np.searchsorted(td, S))
        if k >= len(td) or td[i] != D or td[k] != S:
            continue
        rec = {"buy": str(D), "sell": str(S), "n_L": len(g),
               "topix": ((tc[k] + paid(tdiv, TOPIX_ETF, D, S)) / to[i] - 1) * 100}
        for b in BASKETS:
            p = pick(g, b)
            rec[b] = p["tr"].mean() - COST if len(p) >= TOP_N else np.nan
            if b in ("B_div", "B_high52", "B_mom"):
                for r, x in enumerate(p.itertuples(), 1):
                    chosen.append({"buy": str(D), "basket": b, "rank": r, "ticker": x.ticker, "tr": x.tr,
                                   "divy": x.divy, "high52": x.high52})
        for n in (5, 3):
            a, b_ = pick(g, MIX[0]).head(n)["tr"], pick(g, MIX[1]).head(n)["tr"]
            rec[f"mix{n}"] = (a.mean() + b_.mean()) / 2 - COST if len(a) == n and len(b_) == n else np.nan
        rec["mix"] = (rec[MIX[0]] + rec[MIX[1]]) / 2
        out.append(rec)
    return pd.DataFrame(out), pd.DataFrame(chosen)


def stats(m: pd.DataFrame, col: str, bench: str = "topix") -> dict:
    x = m[["buy", col, bench]].dropna()
    d = (x[col] - x[bench]).to_numpy()
    yr = pd.Series(d).groupby(x["buy"].str[:4].to_numpy()).sum()
    eq = np.cumprod(1 + x[col].to_numpy() / 100)
    eb = np.cumprod(1 + x[bench].to_numpy() / 100)
    sd = d.std(ddof=1)
    return {"n": len(d), "per_year": d.mean() * PER_YEAR, "t": d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else np.nan,
            "te": sd * np.sqrt(PER_YEAR), "win_years": int((yr > 0).sum()), "years": len(yr),
            "first": yr[yr.index < SPLIT].sum(), "second": yr[yr.index >= SPLIT].sum(),
            "cagr": (eq[-1] ** (PER_YEAR / len(d)) - 1) * 100, "cagr_bench": (eb[-1] ** (PER_YEAR / len(d)) - 1) * 100,
            "dd": float((eq / np.maximum.accumulate(eq) - 1).min() * 100),
            "dd_bench": float((eb / np.maximum.accumulate(eb) - 1).min() * 100), "by_year": yr.round(1).to_dict()}


def verdict(old: pd.DataFrame, both: pd.DataFrame) -> dict:
    """docs/verify_plan_2027-01-01.md の合格の線（案1）。"""
    a, b, c = stats(old, "mix"), stats(both, "mix"), stats(old, "mix", "B_all")
    checks = {
        f"2009〜2017 の差が年+{EDGE_MIN:g}%以上": a["per_year"] >= EDGE_MIN,
        f"9年のうち{YEARS_MIN}年以上で勝つ": a["win_years"] >= YEARS_MIN,
        "前半（〜2013）と後半（2014〜）の両方でプラス": a["first"] > 0 and a["second"] > 0,
        f"2009〜2025 を通した t 値が {T_ALL:g} 以上": b["t"] >= T_ALL,
        "同じ100銘柄を全部持つより良い（2009〜2017）": c["per_year"] > 0,
    }
    return {"checks": checks, "pass": all(checks.values())}


def main(argv: list[str]) -> int:
    if argv and argv[0] == "download" and len(argv) == 3 and argv[1] in FETCH:
        download(argv[1], argv[2])
        return 0
    if argv and argv[0] == "run" and len(argv) == 5:
        from .data import load_universe

        uni = load_universe()
        topix = index_series(argv[3])
        h0, e0 = load_prices(argv[1])
        h1, e1 = load_prices(argv[2])
        out = Path(argv[4])
        out.mkdir(parents=True, exist_ok=True)
        old, c0 = months(on_calendar(h0, topix[0]), e0, topix, uni, OLD)
        new, c1 = months(on_calendar(h1, topix[0]), e1, topix, uni, NEW)
        both = pd.concat([old.assign(part="old"), new.assign(part="new")], ignore_index=True)
        both.to_csv(out / "verify_big_months.csv", index=False)
        pd.concat([c0, c1]).to_csv(out / "verify_big_picks.csv.gz", index=False)
        rows = []
        for name, m in (("2009-2017", old), ("2018-2025", new), ("2009-2025", both)):
            for col in ("mix", "B_div", "B_high52", "B_mom", "mix5", "mix3", "B_all", "L_all"):
                rows.append({"period": name, "what": col, **stats(m, col)})
            rows.append({"period": name, "what": "mix − B_all", **stats(m, "mix", "B_all")})
        s = pd.DataFrame(rows)
        s.to_csv(out / "verify_big_summary.csv", index=False)
        pd.set_option("display.width", 250, "display.max_columns", 40)
        print(s.drop(columns="by_year").round(2).to_string(index=False))
        for r in rows:
            if r["what"] in ("mix", "B_div", "B_high52"):
                print(r["period"], r["what"], r["by_year"])
        v = verdict(old, both)
        print("\n判定（案1）")
        for k, ok in v["checks"].items():
            print("  ", "○" if ok else "×", k)
        print("  →", "合格" if v["pass"] else "不合格")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

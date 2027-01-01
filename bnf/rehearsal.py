"""予行演習: AI がまだ知らない 2026年11〜12月の引け前（14:50）の場面を作り、選んだ株の翌朝の寄りまでの成績を出す。

ルールと合格の線は docs/bnf_rehearsal_plan_2027-01-02.md（AI に解かせる前に決めた）。お金は使わない。GitHub Actions の中で動かす:
    python -m bnf.rehearsal index INDEX5.npz                         … 指数の5分足と、1年分の日足を取る
    python -m bnf.rehearsal check DAILY.npz FIVE.npz INDEX5.npz      … 5分足と日足が合っているか（成績は出さない）
    python -m bnf.rehearsal build DAILY.npz FIVE.npz INDEX5.npz OUT  … 場面（AI に渡す）と答え合わせの表
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stockbot.data import _one, load_universe

from .features import load, sectors

NOW, BUY = "14:45", "14:55"                       # 5分足の始まりの時刻。14:45 の足の終わり = 14:50（場面）、14:55 の足の終わり = 15:00（買う値段）
FIRST, LAST = "2026-11-04", "2026-12-29"          # 場面を作る日（翌朝の寄りが分かる日まで）
IDX = ("^N225", "1306.T")


def fetch_index(path: str, log=print) -> None:
    import yfinance as yf

    today = pd.Timestamp.now(tz="Asia/Tokyo").normalize().tz_localize(None)
    raw = yf.download(list(IDX), start=str((today - pd.Timedelta(days=59)).date()), end=str((today + pd.Timedelta(days=1)).date()), interval="5m",
                      auto_adjust=False, progress=False, group_by="ticker", threads=1)
    day = yf.download(list(IDX), start="2025-08-01", end=str((today + pd.Timedelta(days=1)).date()), interval="1d", auto_adjust=False,
                      progress=False, group_by="ticker", threads=1)
    out = {}
    for t in IDX:
        f = _one(raw, t).droplevel(1, axis=1)
        ix = pd.DatetimeIndex(f.index)
        ix = (ix if ix.tz is not None else ix.tz_localize("UTC")).tz_convert("Asia/Tokyo").tz_localize(None)
        g = _one(day, t).droplevel(1, axis=1)
        k = t.strip("^").replace(".T", "")
        out[f"t_{k}"], out[f"x_{k}"] = ix.values.astype("datetime64[m]").astype("int64"), f[["Open", "High", "Low", "Close"]].to_numpy(float)
        out[f"d_{k}"], out[f"y_{k}"] = pd.DatetimeIndex(g.index).values.astype("datetime64[D]").astype("int64"), g[["Open", "High", "Low", "Close"]].to_numpy(float)
        log(f"rehearsal: {t} 5分足 {len(f)} 本（{ix.min()}〜{ix.max()}）・日足 {len(g)} 日")
    np.savez_compressed(path, **out)


class Five:
    def __init__(self, path: str, daily):
        with np.load(path) as z:
            self.t = z["times"].astype("datetime64[m]")
            self.tickers = [str(x) for x in z["tickers"]]
            self.x = {k: z[k].astype(np.float64) for k in "OHLCV"}
        self.day = self.t.astype("datetime64[D]")
        self.hm = np.array([str(v)[11:16] for v in self.t])
        # 5分足は分割の割り直しが日足と違うことがあるので、その日の最後の値段どうしの比で日足にそろえる（ふつうは1）
        C = daily.C.reindex(columns=self.tickers)
        self.fix = {}
        for d in np.unique(self.day):
            p = pd.DataFrame(self.x["C"][self.day == d]).ffill().iloc[-1].to_numpy()
            q = C.loc[pd.Timestamp(d)].to_numpy() if pd.Timestamp(d) in C.index else np.full(len(p), np.nan)
            r = q / p
            self.fix[d] = np.where(np.isfinite(r) & (np.abs(np.log(np.where(r > 0, r, 1))) > np.log(1.3)), r, 1.0)

    def upto(self, d, hm: str) -> dict:
        """その日の、その時刻までの足だけから作る。"""
        w = (self.day == np.datetime64(d, "D")) & (self.hm <= hm)
        f = self.fix[np.datetime64(d, "D")]
        o, h, lo, c, v = (self.x[k][w] for k in "OHLCV")
        last = pd.DataFrame(c).ffill().iloc[-1].to_numpy() if len(c) else np.full(len(self.tickers), np.nan)
        first = pd.DataFrame(o).bfill().iloc[0].to_numpy() if len(o) else last
        with np.errstate(all="ignore"):
            return {"open": first * f, "high": np.nanmax(h, axis=0) * f, "low": np.nanmin(lo, axis=0) * f, "last": last * f,
                    "vol": np.nansum(v, axis=0) / f, "tov": np.nansum(c * v, axis=0)}


def check(daily: str, five: str, index: str, log=print) -> None:
    b = load(daily, log)
    f = Five(five, b)
    days = [d for d in np.unique(f.day)]
    log(f"check: 5分足 {len(f.tickers)} 銘柄 × {len(days)} 日（{days[0]}〜{days[-1]}）、時刻 {sorted(set(f.hm))[:3]}…{sorted(set(f.hm))[-4:]}")
    rows = []
    for d in days:
        full, now = f.upto(d, "15:59"), f.upto(d, NOW)
        k = pd.Timestamp(d)
        D = {x: getattr(b, x).loc[k].reindex(f.tickers).to_numpy() for x in "OHLCV"}
        ok = np.isfinite(full["last"]) & np.isfinite(D["C"]) & (D["V"] > 0)
        dif = lambda a, c: float(np.nanmean(np.abs(a[ok] / c[ok] - 1) < 0.002))
        rows.append((d, int(ok.sum()), dif(full["last"], D["C"]), dif(full["open"], D["O"]), dif(full["high"], D["H"]), dif(full["low"], D["L"]),
                     float(np.nanmedian(full["vol"][ok] / D["V"][ok])), float(np.nanmedian(now["vol"][ok] / D["V"][ok])),
                     float(np.nanmedian(now["tov"][ok] / (D["C"] * D["V"])[ok])), int((f.fix[d] != 1).sum())))
    r = pd.DataFrame(rows, columns=["day", "n", "終値が合う", "始値", "高値", "安値", "出来高の比(1日)", "出来高の比(14:50まで)", "代金の比(14:50まで)", "割り直し"])
    log(r.round(3).to_string(index=False))
    tov = (b.C * b.V)[FIRST:"2026-12-30"]
    log(f"check: 1日の売買代金の合計（兆円） 中央値 {tov.sum(axis=1).median() / 1e12:.2f}、10億円以上の銘柄 {(tov >= 1e9).sum(axis=1).median():.0f}・"
        f"30億 {(tov >= 3e9).sum(axis=1).median():.0f}・50億 {(tov >= 5e9).sum(axis=1).median():.0f}・100億 {(tov >= 1e10).sum(axis=1).median():.0f}"
        f"（出来高のある銘柄 {(b.V[FIRST:] > 0).sum(axis=1).median():.0f}）")
    with np.load(index) as z:
        for k in ("N225", "1306"):
            t, x = z[f"t_{k}"].astype("datetime64[m]"), z[f"x_{k}"]
            dd = np.unique(t.astype("datetime64[D]"))
            log(f"check: 指数 {k} 5分足 {len(dd)} 日・1日 {len(t) / len(dd):.0f} 本、欠け {int(np.isnan(x).any(axis=1).sum())}")


def main(argv: list[str]) -> int:
    pd.set_option("display.width", 220, "display.max_columns", 30)
    if argv[0] == "index":
        fetch_index(argv[1])
    elif argv[0] == "check":
        check(*argv[1:4])
    elif argv[0] == "build":
        build(argv[1], argv[2], argv[3], Path(argv[4]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

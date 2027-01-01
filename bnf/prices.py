"""本人が売買していたころ（2000〜2009年）の日足を取る。GitHub Actions の中で動かす（.github/workflows/bnf.yml）。

    python -m bnf.prices PX.npz

株価は yfinance だけ。今の銘柄リストと、本人が持っていて今は上場していない銘柄（EXTRA。Yahoo に残っていれば使う）。
Yahoo の株価と出来高は今までの分割・併合で割り直してあるので、当時の値段に戻せるように、分割の比率も全部取る。
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from stockbot.data import _one, load_universe

FETCH = ("1999-10-01", "2009-06-30")
# 本人の持ち越し一覧にあって、今の銘柄リストに無いもの
EXTRA = ("1756", "1757", "1805", "1819", "1821", "1890", "2377", "2399", "3715", "3725", "3736", "3738", "4281", "4753", "4823",
         "6790", "8404", "8545", "8890", "8902", "8921", "8922", "9448", "2732", "4282", "5103", "5405", "5407", "5476", "5479",
         "5738", "6453", "6793", "7736", "8003", "9152", "2056", "2107", "4800", "4831", "5009", "5739", "6213", "6839", "8027",
         "8038", "8263", "5807", "6423", "6502", "6764", "6670", "1889", "2389", "2392", "5566", "8606", "8607", "8611", "5002",
         "8571", "8423", "4660", "6665", "3755", "8936")
INDEX = ("^N225", "^GSPC", "^IXIC", "^DJI", "^VIX", "JPY=X")
FIELDS = ("Open", "High", "Low", "Close", "Volume")


def _fetch(part, log, **kw):
    import yfinance as yf

    try:
        raw = yf.download(part, auto_adjust=False, actions=True, progress=False, group_by="ticker", threads=4, **kw)
    except Exception as e:
        log(f"bnf: 取得に失敗（{len(part)}銘柄）: {e!r}"[:200])
        return None
    return None if raw is None or raw.empty else raw


def _splits(raw, t, out):
    if raw is None or (t, "Stock Splits") not in raw.columns:
        return
    s = raw[t]["Stock Splits"].fillna(0)
    out.extend((t, str(pd.Timestamp(d).date()), float(x)) for d, x in s[s > 0].items())


def download(path: str, log=print) -> None:
    uni = load_universe()["ticker"].astype(str).tolist()
    tickers = uni + [f"{c}.T" for c in EXTRA if f"{c}.T" not in set(uni)]
    frames, splits = {}, []
    for size in (100, 20):
        missing = [t for t in tickers if t not in frames]
        for i in range(0, len(missing), size):
            part = missing[i:i + size]
            raw = _fetch(part, log, start=FETCH[0], end=FETCH[1], interval="1d")
            for t in part if raw is not None else []:
                df = _one(raw, t)
                if df is not None:
                    frames[t] = df.droplevel(1, axis=1)[list(FIELDS)]
                    _splits(raw, t, splits)
            time.sleep(1.0)
        log(f"bnf: 日足 {len(frames)}/{len(tickers)} 銘柄")
    got = [t for t in tickers if t in frames]
    for i in range(0, len(got), 100):                       # このあと今日までの分割・併合（月ごとの表で足りる）
        part = got[i:i + 100]
        raw = _fetch(part, log, start=FETCH[1], interval="1mo")
        for t in part if raw is not None else []:
            _splits(raw, t, splits)
        time.sleep(1.0)
    idx = pd.DatetimeIndex(sorted(set().union(*[set(pd.DatetimeIndex(f.index).normalize()) for f in frames.values()])))

    def stack(k, names, src):
        cols = {}
        for t in names:
            s = src[t][k].astype(float)
            s.index = pd.DatetimeIndex(s.index).normalize()
            cols[t] = s[~s.index.duplicated(keep="last")]
        return pd.DataFrame(cols, index=idx).reindex(columns=names).to_numpy(dtype=np.float64)

    ix = {}
    raw = _fetch(list(INDEX), log, start=FETCH[0], end=FETCH[1], interval="1d")
    for t in INDEX:
        df = _one(raw, t)
        if df is not None:
            ix[t] = df.droplevel(1, axis=1).reindex(columns=list(FIELDS))
    days = pd.DatetimeIndex(sorted(set().union(*[set(pd.DatetimeIndex(f.index).normalize()) for f in ix.values()])))
    xi = np.full((len(days), len(INDEX), 5), np.nan)
    for j, t in enumerate(INDEX):
        if t in ix:
            f = ix[t].copy()
            f.index = pd.DatetimeIndex(f.index).normalize()
            xi[:, j, :] = f[~f.index.duplicated(keep="last")].reindex(days).to_numpy(dtype=np.float64)
    splits = sorted(set(splits))
    np.savez_compressed(
        path, dates=idx.values.astype("datetime64[D]").astype("int64"), tickers=np.array(got),
        **{k[0]: stack(k, got, frames) for k in FIELDS},
        sp_ticker=np.array([s[0] for s in splits]), sp_date=np.array([s[1] for s in splits], dtype="datetime64[D]").astype("int64"),
        sp_ratio=np.array([s[2] for s in splits], dtype=np.float64),
        ix_dates=days.values.astype("datetime64[D]").astype("int64"), ix_tickers=np.array(INDEX), IX=xi)
    extra = [t for t in got if t not in set(uni)]
    log(f"bnf: 保存 {path}（{len(idx)} 日 × {len(got)}/{len(tickers)} 銘柄、分割 {len(splits)} 件、指数 {sorted(ix)}）")
    log(f"bnf: 今は上場していないのに取れた銘柄 {len(extra)}: {' '.join(extra)}")


if __name__ == "__main__":
    download(sys.argv[1])

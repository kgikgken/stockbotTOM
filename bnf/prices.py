"""本人が売買していたころ（2000〜2009年）の日足を取る。GitHub Actions の中で動かす（.github/workflows/bnf.yml）。

    python -m bnf.prices PX.npz [前に途中まで取れた PX.npz]             … 1999-10〜2009-06
    python -m bnf.prices late LATE.npz                                … 2008-06〜2026-01（勝てるかの確かめ用。2026-02〜07 は取らない）

株価は yfinance だけ。今の銘柄リストと、本人が持っていて今は上場していない銘柄（EXTRA。Yahoo に残っていれば使う）。
Yahoo の株価と出来高は今までの分割・併合で割り直してあるので、当時の値段に戻せるように、分割の比率も全部取る。
"""
from __future__ import annotations

import logging
import os
import re
import sys
import time

import numpy as np
import pandas as pd

from stockbot.data import _one, load_universe

FETCH = ("1999-10-01", "2009-06-30")
LATE = ("2008-06-01", "2026-01-31")
# 本人の持ち越し一覧にあって、今の銘柄リストに無いもの
EXTRA = ("1756", "1757", "1805", "1819", "1821", "1890", "2377", "2399", "3715", "3725", "3736", "3738", "4281", "4753", "4823",
         "6790", "8404", "8545", "8890", "8902", "8921", "8922", "9448", "2732", "4282", "5103", "5405", "5407", "5476", "5479",
         "5738", "6453", "6793", "7736", "8003", "9152", "2056", "2107", "4800", "4831", "5009", "5739", "6213", "6839", "8027",
         "8038", "8263", "5807", "6423", "6502", "6764", "6670", "1889", "2389", "2392", "5566", "8606", "8607", "8611", "5002",
         "8571", "8423", "4660", "6665", "3755", "8936")
INDEX = ("^N225", "^GSPC", "^IXIC", "^DJI", "^VIX", "JPY=X")
FIELDS = ("Open", "High", "Low", "Close", "Volume")


class _Caught(logging.Handler):
    """yfinance が書き出すエラーから、取りすぎで断られた銘柄だけを拾う（上場前で足が無い銘柄と区別する）。"""

    def __init__(self):
        super().__init__()
        self.limited: set = set()

    def emit(self, record):
        m = record.getMessage()
        if any(k in m for k in ("RateLimit", "rate-limited", "locked", "imeout", "timed out", "Connection")):
            self.limited |= set(re.findall(r"'([0-9A-Z^=]+(?:\.T|))'", m.split("]: ")[0]))


def _fetch(part, log, **kw):
    """(表, 取りすぎで断られた銘柄)。"""
    import yfinance as yf

    caught = _Caught()
    lg = logging.getLogger("yfinance")
    lg.addHandler(caught)
    try:
        raw = yf.download(part, auto_adjust=False, actions=True, progress=False, group_by="ticker", threads=2, **kw)
    except Exception as e:
        log(f"bnf: 取得に失敗（{len(part)}銘柄）: {e!r}"[:200])
        return None, set(part)
    finally:
        lg.removeHandler(caught)
    return (None if raw is None or raw.empty else raw), caught.limited & set(part)


def _all(tickers, log, take, label, size=40, rounds=12, pause=2.0, rest=120, **kw):
    """全部の銘柄を、断られたら休みながら取る。断られていない銘柄（足が無い銘柄）は取り直さない。"""
    todo = list(tickers)
    for k in range(rounds):
        again = []
        for i in range(0, len(todo), size):
            part = todo[i:i + size]
            raw, limited = _fetch(part, log, **kw)
            for t in part if raw is not None else []:
                if t not in limited:
                    take(raw, t)
            again += [t for t in part if t in limited]
            time.sleep(rest if limited else pause)          # 断られたら、少し長く休んでから次へ
        log(f"bnf: {label} {k + 1}回目 {len(todo)} 銘柄のうち {len(again)} 銘柄が断られた")
        if not again:
            break
        todo = again
    return todo if again else []


def _splits(raw, t, out):
    if raw is None or (t, "Stock Splits") not in raw.columns:
        return
    s = raw[t]["Stock Splits"].fillna(0)
    out.extend((t, str(pd.Timestamp(d).date()), float(x)) for d, x in s[s > 0].items())


def resume(path: str) -> tuple[dict, list]:
    """前に途中まで取れた分。"""
    if not os.path.exists(path):
        return {}, []
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    idx = pd.DatetimeIndex(d["dates"].astype("datetime64[D]"))
    frames = {}
    for j, t in enumerate(d["tickers"]):
        f = pd.DataFrame({k: d[k[0]][:, j] for k in FIELDS}, index=idx).dropna(how="all")
        frames[str(t)] = f
    splits = [(str(a), str(b.astype("datetime64[D]")), float(c)) for a, b, c in zip(d["sp_ticker"], d["sp_date"], d["sp_ratio"])]
    return frames, splits


def download(path: str, old: str = "", log=print, span: tuple = FETCH, extra: tuple = EXTRA) -> None:
    uni = load_universe()["ticker"].astype(str).tolist()
    tickers = uni + [f"{c}.T" for c in extra if f"{c}.T" not in set(uni)]
    frames, splits = resume(old)
    log(f"bnf: 前に取れた分 {len(frames)} 銘柄・分割 {len(splits)} 件")
    checked: set = set()

    def bars(raw, t):
        df = _one(raw, t)
        if df is not None:
            frames[t] = df.droplevel(1, axis=1)[list(FIELDS)]
            _splits(raw, t, splits)

    def later(raw, t):
        checked.add(t)
        _splits(raw, t, splits)

    left = _all([t for t in tickers if t not in frames], log, bars, "日足", start=span[0], end=span[1], interval="1d")
    got = [t for t in tickers if t in frames]
    left2 = _all(got, log, later, "分割", size=80, start=span[1], interval="1mo")     # このあと今日までの分割・併合（月ごとの表で足りる）
    log(f"bnf: 最後まで断られた銘柄 日足 {len(left)}・分割 {len(left2)}: {' '.join((left + left2)[:30])}")
    idx = pd.DatetimeIndex(sorted(set().union(*[set(pd.DatetimeIndex(f.index).normalize()) for f in frames.values()])))

    def stack(k, names, src):
        cols = {}
        for t in names:
            s = src[t][k].astype(float)
            s.index = pd.DatetimeIndex(s.index).normalize()
            cols[t] = s[~s.index.duplicated(keep="last")]
        return pd.DataFrame(cols, index=idx).reindex(columns=names).to_numpy(dtype=np.float64)

    ix = {}

    def index(raw, t):
        df = _one(raw, t)
        if df is not None:
            ix[t] = df.droplevel(1, axis=1).reindex(columns=list(FIELDS))

    _all(INDEX, log, index, "指数", start=span[0], end=span[1], interval="1d")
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
    if sys.argv[1] == "late":
        download(sys.argv[2], span=LATE, extra=())
    else:
        download(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")

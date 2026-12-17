"""データの読み込み（銘柄リスト・決算日・信用残）と株価の取得（yfinance）。"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import yfinance as yf

from .config import CFG, path
from .indicators import enrich_technicals, safe_float

HISTORY_PERIOD = CFG["history"]["period"]
MIN_HISTORY_DAYS = CFG["history"]["min_days"]
HISTORY_TAIL = CFG["history"]["tail"]
HISTORY_BATCH = int(CFG["history"].get("batch", 0))   # 0 なら1銘柄ずつ（2025-11 版の取り方）
BATCH_PAUSE = 1.0             # 塊と塊の間の秒数（Yahoo に負担をかけすぎない）
SINGLE_FALLBACK_MAX = 200     # まとめて取れなかった銘柄を1銘柄ずつ取り直す上限（これより多いのは Yahoo の不調）
PRICE_COLS = ("Adj Close", "Close", "High", "Low", "Open", "Volume")   # 1銘柄ずつ取ったときの列の並び


# ==========================================
# 参照データ
# ==========================================

def load_universe() -> pd.DataFrame:
    df = pd.read_csv(path("universe"))
    df = df.dropna(subset=["ticker", "name", "sector"])
    df["ticker"] = df["ticker"].astype(str)
    df["name"] = df["name"].astype(str)
    df["sector"] = df["sector"].astype(str)
    return df


def load_earnings() -> pd.DataFrame:
    """決算発表予定日（JPX。列 code,date,name）→ ticker, earnings_date（date 型）。無ければ空。"""
    p = path("earnings")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["ticker", "earnings_date"])
    df = pd.read_csv(p, dtype=str).fillna("")
    df["ticker"] = df["code"].str.strip().str.upper() + ".T"
    df["earnings_date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    return df.dropna(subset=["earnings_date"])[["ticker", "earnings_date"]].reset_index(drop=True)


def load_credit() -> pd.DataFrame:
    p = path("credit")
    if not os.path.exists(p):
        return pd.DataFrame(
            columns=["ticker", "margin_ratio", "margin_buy", "margin_sell"]
        )
    df = pd.read_csv(p)
    df["ticker"] = df["ticker"].astype(str)
    for col in ["margin_ratio", "margin_buy", "margin_sell"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    return df


# ==========================================
# 株価
# ==========================================

def trim_to(df: pd.DataFrame | None, cutoff) -> pd.DataFrame | None:
    """cutoff（date）より後の足を捨てる（取引時間中に動いたときの、まだ確定していない今日の足）。"""
    if df is None or cutoff is None or len(df) == 0:
        return df
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return df[idx.normalize() <= pd.Timestamp(cutoff)]


def _finish(df: pd.DataFrame | None, cutoff) -> pd.DataFrame | None:
    """取った日足を判定に使う形にする（未確定の足を捨て、直近 HISTORY_TAIL 本、短すぎる銘柄は外す）。"""
    if df is None or df.empty:
        return None

    df = trim_to(df, cutoff)
    df = df.tail(HISTORY_TAIL)
    if len(df) < MIN_HISTORY_DAYS:
        return None

    df = enrich_technicals(df)
    return df


def fetch_history(ticker: str, cutoff=None) -> pd.DataFrame | None:
    """1銘柄ずつ取る（2025-11 版の取り方。まとめて取れなかった銘柄の取り直しにも使う）。"""
    try:
        df = yf.download(
            ticker,
            period=HISTORY_PERIOD,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )
    except Exception:
        return None

    return _finish(df, cutoff)


def _one(raw: pd.DataFrame | None, ticker: str) -> pd.DataFrame | None:
    """まとめて取った表から1銘柄を取り出し、1銘柄ずつ取ったときと同じ形（列の並び・2段の列名）にする。

    まとめて取ると日付が全銘柄でそろえられ、その銘柄に足が無い日は空の行になるので、その行は捨てる。
    """
    if raw is None or raw.empty or not isinstance(raw.columns, pd.MultiIndex):
        return None
    if ticker not in set(raw.columns.get_level_values(0)):
        return None
    sub = raw[ticker].dropna(how="all")
    if sub.empty or "Close" not in sub.columns or sub["Close"].notna().sum() == 0:
        return None
    cols = [c for c in PRICE_COLS if c in sub.columns]
    sub = sub[cols].copy()
    sub.columns = pd.MultiIndex.from_tuples([(c, ticker) for c in cols], names=["Price", "Ticker"])
    return sub


def fetch_histories(tickers: list[str], cutoff=None, chunk: int = HISTORY_BATCH, log=print) -> dict:
    """日足をまとめて取る（1銘柄ずつ取るのと同じ足。3,700 銘柄で十数分→数分）。

    戻り値: {銘柄: 判定に使う日足（短すぎる銘柄は None）}。取れなかった銘柄は入らない。
    まとめて返らなかった銘柄は、小さい塊で1回、それでもだめなら1銘柄ずつ取り直す。
    """
    raw_frames: dict = {}
    for size in (chunk, 20):
        missing = [t for t in tickers if t not in raw_frames]
        if not missing:
            break
        for i in range(0, len(missing), size):
            part = missing[i:i + size]
            try:
                raw = yf.download(
                    part, period=HISTORY_PERIOD, interval="1d", auto_adjust=False,
                    progress=False, group_by="ticker", threads=4,
                )
            except Exception as e:
                log(f"data: 日足の取得に失敗（{len(part)}銘柄）: {e!r}"[:200])
                raw = None
            for t in part:
                df = _one(raw, t)
                if df is not None:
                    raw_frames[t] = df
            if BATCH_PAUSE:
                time.sleep(BATCH_PAUSE)
    n_batch = len(raw_frames)
    out = {t: _finish(df, cutoff) for t, df in raw_frames.items()}
    missing = [t for t in tickers if t not in raw_frames]
    n_single = 0
    if len(missing) <= SINGLE_FALLBACK_MAX:
        for t in missing:
            df = fetch_history(t, cutoff)
            if df is not None:
                out[t] = df
                n_single += 1
    usable = sum(1 for v in out.values() if v is not None)
    log(f"data: 日足 {usable}/{len(tickers)} 銘柄（まとめて {n_batch}、1銘柄ずつ取り直し {n_single}/{len(missing)}、"
        f"{MIN_HISTORY_DAYS}本未満 {len(out) - usable}）")
    return out


def fetch_last_and_change(ticker: str, period: str = "5d") -> tuple[float, float]:
    try:
        df = yf.download(
            ticker,
            period=period,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )
    except Exception:
        return np.nan, np.nan

    if df is None or df.empty or "Close" not in df.columns or len(df) < 2:
        return np.nan, np.nan

    close = df["Close"].astype(float)
    last = safe_float(close.iloc[-1])
    prev = safe_float(close.iloc[-2])
    if not np.isfinite(last) or not np.isfinite(prev) or prev == 0:
        return np.nan, np.nan

    chg = (last / prev - 1.0) * 100.0
    return last, chg

"""データの読み込み（銘柄リスト・決算日・信用残）と株価の取得（yfinance）。"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import yfinance as yf

from .config import CFG, path
from .indicators import enrich_technicals, safe_float

HISTORY_PERIOD = CFG["history"]["period"]
MIN_HISTORY_DAYS = CFG["history"]["min_days"]
HISTORY_TAIL = CFG["history"]["tail"]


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
    p = path("earnings")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["ticker", "earnings_date"])
    df = pd.read_csv(p)
    df["ticker"] = df["ticker"].astype(str)
    if "earnings_date" in df.columns:
        df["earnings_date"] = pd.to_datetime(
            df["earnings_date"], errors="coerce"
        ).dt.date
    else:
        df["earnings_date"] = pd.NaT
    return df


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

def fetch_history(ticker: str) -> pd.DataFrame | None:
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

    if df is None or df.empty:
        return None

    df = df.tail(HISTORY_TAIL)
    if len(df) < MIN_HISTORY_DAYS:
        return None

    df = enrich_technicals(df)
    return df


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
